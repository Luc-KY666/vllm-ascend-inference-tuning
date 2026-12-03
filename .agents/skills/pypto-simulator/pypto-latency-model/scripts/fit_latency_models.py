#!/usr/bin/env python3
"""Fit the deprecated task/feature latency model for diagnostics only.

Strict simulation plans require fit_kernel_latency_models.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from pypto_contract import (
    ContractError,
    canonical_json,
    latency_group_key,
    latency_group_signature,
    latency_key,
    read_json,
    validate_profile_manifest,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument(
        "--min-workloads",
        type=int,
        default=2,
        help="minimum independent capture/workload identities per feature point",
    )
    parser.add_argument(
        "--shape-suite",
        type=Path,
        help="JSON suite declaring required program/features profile points",
    )
    parser.add_argument(
        "--require-shape-suite",
        action="store_true",
        help="fail unless every latency group covers every applicable suite point",
    )
    parser.add_argument(
        "--interpolation-axis",
        action="append",
        default=[],
        metavar="PROGRAM:FEATURE",
        help=(
            "declare an independent numeric interpolation axis for a program; "
            "repeat for multidimensional complete-cell interpolation"
        ),
    )
    parser.add_argument(
        "--require-environment-evidence",
        action="store_true",
        help="require every NPU manifest to include collection environment telemetry",
    )
    parser.add_argument(
        "--max-temperature-span-c",
        type=float,
        default=2.0,
        help="reject merged evidence whose workload mean temperatures span more than this",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="diagnostic-only: write an incomplete model instead of failing",
    )
    return parser.parse_args()


def _interpolation_axes(values: list[str]) -> dict[str, list[str]]:
    policies: dict[str, list[str]] = defaultdict(list)
    for raw in values:
        program, separator, feature = raw.partition(":")
        if not separator or not program.strip() or not feature.strip():
            raise ContractError(
                f"invalid interpolation axis {raw!r}; expected PROGRAM:FEATURE"
            )
        program = program.strip()
        feature = feature.strip()
        if feature in policies[program]:
            raise ContractError(f"duplicate interpolation axis: {program}:{feature}")
        policies[program].append(feature)
    return dict(policies)


def _shape_suite(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    data = read_json(path)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ContractError("shape suite must have schema_version=1")
    points = data.get("points")
    if not isinstance(points, list) or not points:
        raise ContractError("shape suite points must be a non-empty list")
    normalized = []
    seen = set()
    for index, point in enumerate(points):
        if not isinstance(point, dict) or not isinstance(point.get("program"), str):
            raise ContractError(f"shape suite point {index} requires program")
        raw_features = point.get("features")
        if not isinstance(raw_features, dict) or not raw_features:
            raise ContractError(f"shape suite point {index} requires features")
        latency_features = point.get("latency_features", raw_features)
        if not isinstance(latency_features, dict) or not latency_features:
            raise ContractError(
                f"shape suite point {index} latency_features must be a non-empty object"
            )
        key = (point["program"], canonical_json(latency_features))
        if key in seen:
            raise ContractError(f"duplicate shape suite point: {key}")
        seen.add(key)
        normalized.append(
            {
                "program": point["program"],
                "features": latency_features,
                "feature_source": (
                    "latency_features" if "latency_features" in point else "features"
                ),
            }
        )
    return normalized


def _shape_coverage(
    output_groups: list[dict[str, Any]], suite: list[dict[str, Any]]
) -> dict[str, Any]:
    records = []
    for expected in suite:
        expected_key = canonical_json(expected["features"])
        expected_phase = expected["features"].get("phase")
        groups = [
            group
            for group in output_groups
            if (
                group["signature"].get("program") == expected["program"]
                or any(
                    point.get("features", {}).get("program") == expected["program"]
                    for point in group.get("points", [])
                )
            )
            and (
                expected_phase is None
                or group["signature"].get("phase") in (None, expected_phase)
            )
        ]
        missing = [
            group["latency_group_key"]
            for group in groups
            if expected_key
            not in {
                canonical_json(point.get("features", {}))
                for point in group["points"]
            }
        ]
        records.append(
            {
                "program": expected["program"],
                "features": expected["features"],
                "feature_source": expected.get("feature_source", "features"),
                "group_count": len(groups),
                "missing_group_keys": missing,
                "complete": bool(groups) and not missing,
            }
        )
    return {
        "schema_version": 1,
        "suite_point_count": len(suite),
        "complete": bool(suite) and all(record["complete"] for record in records),
        "points": records,
    }


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty sample")
    ordered = sorted(float(value) for value in values)

    def quantile(fraction: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * weight

    trim = int(len(ordered) * 0.10)
    trimmed = ordered[trim:len(ordered) - trim] if trim else ordered
    return {
        "mean_duration_us": float(statistics.mean(ordered)),
        "trimmed_mean_duration_us": float(statistics.mean(trimmed)),
        "median_duration_us": quantile(0.50),
        "p75_duration_us": quantile(0.75),
        "p90_duration_us": quantile(0.90),
        "p95_duration_us": quantile(0.95),
        "min_duration_us": ordered[0],
        "max_duration_us": ordered[-1],
    }


def _point_record(
    samples: list[float],
    slot_samples: dict[str, list[float]],
    block_samples: dict[str, list[list[float]]],
) -> dict[str, Any]:
    subslot_models = {}
    for slot, values in sorted(slot_samples.items()):
        if not values:
            continue
        model = {
            "sample_count": len(values),
            **_summary(values),
        }
        vectors = block_samples.get(slot, [])
        if vectors and len({len(vector) for vector in vectors}) == 1:
            rank_values = [
                [float(vector[index]) for vector in vectors]
                for index in range(len(vectors[0]))
            ]
            rank_summaries = [_summary(values) for values in rank_values]
            model.update(
                {
                    "block_rank_median_durations_us": [
                        summary["median_duration_us"] for summary in rank_summaries
                    ],
                    "block_rank_mean_durations_us": [
                        summary["mean_duration_us"] for summary in rank_summaries
                    ],
                    "block_rank_trimmed_mean_durations_us": [
                        summary["trimmed_mean_duration_us"] for summary in rank_summaries
                    ],
                    "block_rank_p75_durations_us": [
                        summary["p75_duration_us"] for summary in rank_summaries
                    ],
                    "block_rank_p90_durations_us": [
                        summary["p90_duration_us"] for summary in rank_summaries
                    ],
                    "block_rank_p95_durations_us": [
                        summary["p95_duration_us"] for summary in rank_summaries
                    ],
                    "block_distribution_sample_count": len(vectors),
                }
            )
        subslot_models[slot] = model
    return {
        "sample_count": len(samples),
        **_summary(samples),
        "subslot_models": subslot_models,
    }


def _csv_rows(output_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in output_groups:
        signature = group["signature"]
        for point in group["points"]:
            subslots = point.get("subslot_models", {})
            rows.append(
                {
                    "latency_group_key": group["latency_group_key"],
                    "latency_key": point["latency_key"],
                    "program": signature.get("program", ""),
                    "task_name": signature.get("task_name", ""),
                    "kernel_ids_json": json.dumps(
                        signature.get("kernel_ids", []),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "kernel_names_json": json.dumps(
                        signature.get("kernel_names", []),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "features_json": json.dumps(
                        point.get("features", {}),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "interpolation_axes_json": json.dumps(
                        group.get("interpolation_axes", []),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "duration_us": point["median_duration_us"],
                    "mean_duration_us": point["mean_duration_us"],
                    "trimmed_mean_duration_us": point["trimmed_mean_duration_us"],
                    "p75_duration_us": point["p75_duration_us"],
                    "p90_duration_us": point["p90_duration_us"],
                    "p95_duration_us": point["p95_duration_us"],
                    "min_duration_us": point["min_duration_us"],
                    "max_duration_us": point["max_duration_us"],
                    "confidence": point["confidence"],
                    "sample_count": point["sample_count"],
                    "workload_count": point["workload_count"],
                    "workload_ids_json": json.dumps(
                        point.get("workload_ids", []),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "subslot_durations_json": json.dumps(
                        {
                            slot: model["median_duration_us"]
                            for slot, model in sorted(subslots.items())
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "block_rank_durations_json": json.dumps(
                        {
                            slot: model.get("block_rank_median_durations_us", [])
                            for slot, model in sorted(subslots.items())
                            if model.get("block_rank_median_durations_us")
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                }
            )
    return rows


def _write_lookup_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "latency_group_key",
        "latency_key",
        "program",
        "task_name",
        "kernel_ids_json",
        "kernel_names_json",
        "features_json",
        "interpolation_axes_json",
        "duration_us",
        "mean_duration_us",
        "trimmed_mean_duration_us",
        "p75_duration_us",
        "p90_duration_us",
        "p95_duration_us",
        "min_duration_us",
        "max_duration_us",
        "confidence",
        "sample_count",
        "workload_count",
        "workload_ids_json",
        "subslot_durations_json",
        "block_rank_durations_json",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _environment_audit(environments: list[dict[str, Any]]) -> dict[str, Any]:
    means = []
    records = []
    for environment in environments:
        summary = environment.get("measurement_tail") or environment.get("summary", {})
        temperature = summary.get("temperature_c", {})
        power = summary.get("power_w", {})
        record = {
            "temperature_mean_c": temperature.get("mean"),
            "temperature_min_c": temperature.get("min"),
            "temperature_max_c": temperature.get("max"),
            "power_mean_w": power.get("mean"),
            "sample_count": summary.get("sample_count", 0),
        }
        records.append(record)
        if isinstance(record["temperature_mean_c"], (int, float)):
            means.append(float(record["temperature_mean_c"]))
    return {
        "schema_version": 1,
        "workload_count": len(environments),
        "temperature_mean_span_c": (max(means) - min(means)) if means else None,
        "workloads": records,
    }


def main() -> int:
    args = parse_args()
    if args.min_samples < 1 or args.min_workloads < 1:
        print("error: --min-samples and --min-workloads must be positive", file=sys.stderr)
        return 2

    try:
        suite = _shape_suite(args.shape_suite)
        interpolation_axes = _interpolation_axes(args.interpolation_axis)
    except (OSError, ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    groups: dict[str, dict[str, Any]] = {}
    point_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    point_slots: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    point_blocks: dict[tuple[str, str], dict[str, list[list[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    point_features: dict[tuple[str, str], dict[str, Any]] = {}
    point_latency_keys: dict[tuple[str, str], str] = {}
    point_workloads: dict[tuple[str, str], set[str]] = defaultdict(set)
    source_manifests: list[str] = []
    source_environments: list[dict[str, Any]] = []
    model_identity: tuple[str, str] | None = None

    try:
        for path in args.manifest:
            source_manifests.append(str(path.resolve()))
            manifest = read_json(path)
            validate_profile_manifest(manifest)
            manifest["model"]["model_id"] = str(
                manifest["model"]["model_id"]
            ).casefold()
            current_identity = (
                str(manifest["model"]["family"]).casefold(),
                str(manifest["model"]["model_id"]).casefold(),
            )
            if model_identity is None:
                model_identity = current_identity
            elif current_identity != model_identity:
                raise ContractError(
                    "profile manifests describe different model identities: "
                    f"{model_identity} != {current_identity} ({path})"
                )
            source = manifest.get("source", {})
            environment = source.get("environment")
            if isinstance(environment, dict):
                source_environments.append(environment)
            elif args.require_environment_evidence:
                raise ContractError(
                    f"profile manifest has no collection environment evidence: {path}"
                )
            else:
                source_environments.append({})
            workload_id = str(source.get("workload_id", "")).strip()
            if source.get("npu_measured", False) and not workload_id:
                raise ContractError(f"NPU manifest has no workload_id: {path}")
            if not workload_id:
                workload_id = f"manifest:{path.resolve()}"
            for task in manifest["tasks"]:
                samples = [float(value) for value in task["duration_samples_us"]]
                if not samples:
                    continue
                group_key = latency_group_key(task, manifest["model"])
                signature = latency_group_signature(task, manifest["model"])
                if group_key in groups and groups[group_key]["signature"] != signature:
                    raise ContractError(f"latency-group-key collision for {group_key}")
                groups[group_key] = {"signature": signature}
                features = task.get("features", {})
                feature_key = canonical_json(features)
                point_id = (group_key, feature_key)
                point_features[point_id] = features
                point_latency_keys[point_id] = latency_key(task, manifest["model"])
                point_workloads[point_id].add(workload_id)
                point_samples[point_id].extend(samples)
                for slot, values in task["subslot_duration_samples_us"].items():
                    point_slots[point_id][slot].extend(float(value) for value in values)
                for slot, epochs in task.get(
                    "subslot_block_duration_samples_us", {}
                ).items():
                    point_blocks[point_id][slot].extend(
                        [[float(value) for value in epoch] for epoch in epochs]
                    )
    except (OSError, ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    environment_audit = _environment_audit(source_environments)
    temperature_span = environment_audit["temperature_mean_span_c"]
    if (
        args.require_environment_evidence
        and temperature_span is not None
        and float(temperature_span) > args.max_temperature_span_c
    ):
        write_json(args.output / "fit_error.json", {
            "schema_version": 1,
            "error": "profile environments are not thermally compatible",
            "max_temperature_span_c": args.max_temperature_span_c,
            "environment_audit": environment_audit,
        })
        print(
            "error: profile workload mean temperatures exceed compatibility span "
            f"({temperature_span:.3f} C > {args.max_temperature_span_c:.3f} C)",
            file=sys.stderr,
        )
        return 4

    output_groups: list[dict[str, Any]] = []
    exact_lookup: dict[str, float] = {}
    exact_slot_lookup: dict[str, dict[str, float]] = {}
    low_confidence_points = 0
    for group_key in sorted(groups):
        points = []
        for point_id in sorted((item for item in point_samples if item[0] == group_key), key=lambda item: item[1]):
            record = _point_record(
                point_samples[point_id],
                point_slots[point_id],
                point_blocks[point_id],
            )
            workload_ids = sorted(point_workloads[point_id])
            confidence = (
                "measured"
                if record["sample_count"] >= args.min_samples
                and len(workload_ids) >= args.min_workloads
                else "low_confidence"
            )
            record.update(
                {
                    "latency_key": point_latency_keys[point_id],
                    "features": point_features[point_id],
                    "workload_count": len(workload_ids),
                    "workload_ids": workload_ids,
                    "confidence": confidence,
                }
            )
            low_confidence_points += record["confidence"] == "low_confidence"
            points.append(record)
            exact_lookup[record["latency_key"]] = record["median_duration_us"]
            exact_slot_lookup[record["latency_key"]] = {
                slot: model["median_duration_us"] for slot, model in record["subslot_models"].items()
            }

        all_samples = [sample for point_id, samples in point_samples.items() if point_id[0] == group_key for sample in samples]
        representative = points[0]
        program = str(groups[group_key]["signature"].get("program", ""))
        axes = interpolation_axes.get(program, [])
        for axis in axes:
            if any(
                axis not in point["features"]
                or not isinstance(point["features"][axis], (int, float))
                or isinstance(point["features"][axis], bool)
                for point in points
            ):
                print(
                    f"error: interpolation axis {program}:{axis} is not numeric "
                    f"at every feature point in group {group_key}",
                    file=sys.stderr,
                )
                return 2
        output_groups.append(
            {
                "latency_group_key": group_key,
                "signature": groups[group_key]["signature"],
                "interpolation_axes": axes,
                "feature_point_count": len(points),
                "sample_count": len(all_samples),
                **_summary(all_samples),
                "subslot_models": representative["subslot_models"] if len(points) == 1 else {},
                "confidence": (
                    "measured" if all(point["confidence"] == "measured" for point in points) else "low_confidence"
                ),
                "estimator": "feature_point_median_complete_cell",
                "points": points,
            }
        )

    shape_coverage = _shape_coverage(output_groups, suite)
    if args.require_shape_suite and not shape_coverage["complete"]:
        write_json(args.output / "shape_coverage.json", shape_coverage)
        print("error: required shape suite is incomplete", file=sys.stderr)
        return 2

    reliable = bool(output_groups) and low_confidence_points == 0
    if not reliable and not args.allow_incomplete:
        write_json(
            args.output / "fit_error.json",
            {
                "schema_version": 1,
                "error": "latency model has no reliable data for every point",
                "low_confidence_point_count": low_confidence_points,
                "group_count": len(output_groups),
            },
        )
        print(
            "error: latency model is incomplete; collect reliable independent evidence "
            "or use --allow-incomplete for diagnostics",
            file=sys.stderr,
        )
        return 3

    model_manifest = {
        "schema_version": 1,
        "kind": "pypto_legacy_task_feature_latency_model",
        "producer": "pypto-latency-model",
        "diagnostic_only": True,
        "strict_ready": False,
        "performance_contract": "legacy_task_feature_identity",
        "estimator": "feature_point_median_complete_cell",
        "interpolation": "multilinear_complete_measured_cell",
        "interpolation_axes": interpolation_axes,
        "extrapolation": "reject",
        "status": "baseline" if reliable else "incomplete",
        "source_manifests": source_manifests,
        "group_count": len(output_groups),
        "feature_point_count": len(point_samples),
        "low_confidence_point_count": low_confidence_points,
        "low_confidence_group_count": sum(group["confidence"] == "low_confidence" for group in output_groups),
        "minimum_samples_per_point": args.min_samples,
        "minimum_independent_workloads_per_point": args.min_workloads,
        "shape_suite": str(args.shape_suite.resolve()) if args.shape_suite else None,
        "shape_coverage": shape_coverage,
        "environment_audit": environment_audit,
        "environment_policy": {
            "required": args.require_environment_evidence,
            "max_temperature_span_c": args.max_temperature_span_c,
        },
        "groups": output_groups,
    }
    write_json(args.output / "model_manifest.json", model_manifest)
    write_json(args.output / "shape_coverage.json", shape_coverage)
    write_json(
        args.output / "latency_lookup.json",
        {
            "schema_version": 1,
            "lookup_type": "exact_feature_point_median",
            "durations_us": exact_lookup,
            "subslot_durations_us": exact_slot_lookup,
            "csv": "latency_lookup.csv",
        },
    )
    _write_lookup_csv(args.output / "latency_lookup.csv", _csv_rows(output_groups))
    print(args.output / "model_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
