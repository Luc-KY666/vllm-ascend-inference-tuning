#!/usr/bin/env python3
"""Fit caller-independent kernel latency models from kernel profile manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from pypto_contract import ContractError, canonical_json, read_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--min-workloads", type=int, default=3)
    parser.add_argument("--require-environment-evidence", action="store_true")
    parser.add_argument("--max-temperature-span-c", type=float, default=2.0)
    parser.add_argument("--temperature-risk-threshold-c", type=float, default=2.0)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument(
        "--exclude-kernel-name",
        action="append",
        default=[],
        help="exclude a protocol/wait kernel from fitting and record the exclusion",
    )
    parser.add_argument(
        "--enable-collinear-shape-interpolation",
        action="store_true",
        help=(
            "allow bounded linear interpolation only when ordered input shapes "
            "are collinear between two measured groups of the same kernel"
        ),
    )
    return parser.parse_args()


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        raise ContractError("cannot summarize empty kernel duration samples")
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
    trimmed = ordered[trim : len(ordered) - trim] if trim else ordered
    return {
        "mean_duration_us": float(statistics.mean(ordered)),
        "rms_duration_us": math.sqrt(statistics.mean(value * value for value in ordered)),
        "trimmed_mean_duration_us": float(statistics.mean(trimmed)),
        "median_duration_us": quantile(0.50),
        "p75_duration_us": quantile(0.75),
        "p90_duration_us": quantile(0.90),
        "p95_duration_us": quantile(0.95),
        "min_duration_us": ordered[0],
        "max_duration_us": ordered[-1],
    }


def _environment_audit(environments: list[dict[str, Any]]) -> dict[str, Any]:
    means: list[float] = []
    records = []
    for environment in environments:
        summary = environment.get("measurement_tail") or environment.get("summary", {})
        temperature = summary.get("temperature_c", {})
        value = temperature.get("mean")
        if isinstance(value, (int, float)):
            means.append(float(value))
        records.append(
            {
                "temperature_mean_c": value,
                "sample_count": summary.get("sample_count", 0),
            }
        )
    return {
        "schema_version": 1,
        "workload_count": len(environments),
        "temperature_mean_span_c": max(means) - min(means) if means else None,
        "workloads": records,
    }


def _validate_signature(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError("kernel sample signature must be an object")
    if set(value) != {"kernel_name", "ordered_input_shapes"}:
        raise ContractError("kernel signature must contain only kernel_name and ordered_input_shapes")
    if not isinstance(value["kernel_name"], str) or not value["kernel_name"]:
        raise ContractError("kernel signature requires kernel_name")
    shapes = value["ordered_input_shapes"]
    if not isinstance(shapes, list) or any(
        not isinstance(shape, list)
        or any(not isinstance(dimension, int) or dimension < 0 for dimension in shape)
        for shape in shapes
    ):
        raise ContractError("ordered_input_shapes must be arrays of non-negative integers")
    return {"kernel_name": value["kernel_name"], "ordered_input_shapes": shapes}


def _signature_key(signature: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(signature).encode("utf-8")).hexdigest()[:24]


def _validate_source_evidence(
    profile_path: Path, source: dict[str, Any]
) -> set[str]:
    candidates: list[Path] = [profile_path.parent]
    capture_dir = source.get("capture_dir")
    if isinstance(capture_dir, str) and capture_dir:
        candidates.append(Path(capture_dir))
    seen: set[Path] = set()
    invalidated_keys: set[str] = set()
    for candidate in candidates:
        for parent in (candidate, *candidate.parents):
            if parent in seen:
                continue
            seen.add(parent)
            for marker in sorted(parent.glob("INVALIDATED*.json")):
                try:
                    payload = read_json(marker)
                except (OSError, ValueError) as error:
                    raise ContractError(
                        f"invalid invalidation marker: {marker}: {error}"
                    ) from error
                if marker.name != "INVALIDATED_KERNEL_CELLS.json":
                    raise ContractError(
                        f"profile evidence is invalidated by marker: {marker}"
                    )
                keys = payload.get("invalidated_kernel_shape_keys")
                if (
                    payload.get("schema_version") != 1
                    or payload.get("kind") != "invalidated_kernel_cell"
                    or payload.get("status") != "invalidated"
                    or payload.get("exclude_from_fit") is not True
                    or not isinstance(keys, list)
                    or not keys
                    or any(not isinstance(key, str) or not key for key in keys)
                ):
                    raise ContractError(f"invalid kernel-cell marker schema: {marker}")
                invalidated_keys.update(keys)
            audit = parent / "profile_capture_audit.json"
            if not audit.is_file():
                continue
            try:
                payload = read_json(audit)
            except (OSError, ValueError) as error:
                raise ContractError(
                    f"invalid profile capture audit: {audit}: {error}"
                ) from error
            if payload.get("status") != "accepted":
                raise ContractError(
                    f"profile capture audit is not accepted: {audit}"
                )
    return invalidated_keys


def main() -> int:
    args = parse_args()
    if args.min_samples < 1 or args.min_workloads < 1:
        print("error: minimum sample and workload counts must be positive", file=sys.stderr)
        return 2

    groups: dict[str, dict[str, Any]] = {}
    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    workloads: dict[tuple[str, str], set[str]] = defaultdict(set)
    contexts: dict[str, dict[str, dict[str, Any] | None]] = defaultdict(dict)
    func_ids: dict[str, set[int]] = defaultdict(set)
    subslots: dict[str, set[str]] = defaultdict(set)
    source_manifests: list[str] = []
    environments: list[dict[str, Any]] = []
    excluded_kernel_names = {str(value) for value in args.exclude_kernel_name}
    if any(not name for name in excluded_kernel_names):
        print("error: excluded kernel names must be non-empty", file=sys.stderr)
        return 2
    excluded_sample_counts: dict[str, int] = defaultdict(int)

    try:
        for path in args.manifest:
            manifest = read_json(path)
            if (
                not isinstance(manifest, dict)
                or manifest.get("schema_version") != 1
                or manifest.get("kind") != "pypto_kernel_profile"
                or manifest.get("performance_contract")
                != "duration_by_kernel_name_and_ordered_input_shapes"
                or not isinstance(manifest.get("kernel_samples"), list)
            ):
                raise ContractError(f"invalid kernel profile manifest: {path}")
            source_manifests.append(str(path.resolve()))
            source = manifest.get("source", {})
            invalidated_keys = _validate_source_evidence(path, source)
            environment = source.get("environment")
            if isinstance(environment, dict):
                environments.append(environment)
            elif args.require_environment_evidence:
                raise ContractError(f"kernel profile has no environment evidence: {path}")
            else:
                environments.append({})
            source_workload = str(source.get("workload_id", "")).strip()
            for index, item in enumerate(manifest["kernel_samples"]):
                if not isinstance(item, dict):
                    raise ContractError(f"kernel_samples[{index}] must be an object")
                signature = _validate_signature(item.get("signature"))
                key = _signature_key(signature)
                if str(item.get("kernel_shape_key", "")) != key:
                    raise ContractError(f"kernel sample key does not match signature: {key}")
                values = [float(value) for value in item.get("duration_samples_us", [])]
                if any(not math.isfinite(value) or value < 0 for value in values):
                    raise ContractError(f"invalid duration sample for kernel key {key}")
                kernel_name = str(signature["kernel_name"])
                if kernel_name in excluded_kernel_names:
                    excluded_sample_counts[kernel_name] += len(values)
                    continue
                if key in groups and groups[key] != signature:
                    raise ContractError(f"kernel shape key collision: {key}")
                groups[key] = signature
                context = item.get("latency_context")
                if key in invalidated_keys and context is None:
                    raise ContractError(
                        "unconditioned kernel sample is explicitly invalidated by "
                        f"source evidence: {key}"
                    )
                if context is not None and (
                    not isinstance(context, dict) or not context
                ):
                    raise ContractError(
                        f"kernel latency context must be a non-empty object: {key}"
                    )
                context_key = "" if context is None else canonical_json(context)
                contexts[key][context_key] = context
                samples[(key, context_key)].extend(values)
                workload = str(item.get("workload_id") or source_workload).strip()
                if values and workload:
                    workloads[(key, context_key)].add(workload)
                func_ids[key].update(int(value) for value in item.get("observed_func_ids", []))
                subslots[key].update(str(value) for value in item.get("observed_subslots", []))
        for key, by_context in contexts.items():
            if len({context_key == "" for context_key in by_context}) > 1:
                raise ContractError(
                    f"kernel shape mixes conditioned and unconditioned evidence: {key}"
                )
    except (OSError, ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    audit = _environment_audit(environments)
    span = audit["temperature_mean_span_c"]
    thermal_risk = (
        span is not None and float(span) > args.temperature_risk_threshold_c
    )
    if span is not None and float(span) > args.max_temperature_span_c:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(
            args.output / "fit_error.json",
            {
                "schema_version": 1,
                "error": "profile environments exceed temperature acceptance limit",
                "max_temperature_span_c": args.max_temperature_span_c,
                "temperature_risk_threshold_c": args.temperature_risk_threshold_c,
                "environment_audit": audit,
            },
        )
        print(
            "error: profile temperature span exceeds acceptance limit "
            f"({float(span):.3f} C > {args.max_temperature_span_c:.3f} C)",
            file=sys.stderr,
        )
        return 4
    output_groups = []
    low_confidence = 0
    conditioned_point_count = 0
    try:
        for key in sorted(groups):
            context_points = []
            for context_key, context in sorted(contexts[key].items()):
                point_samples = samples[(key, context_key)]
                if not point_samples:
                    continue
                point_workloads = workloads[(key, context_key)]
                point_confidence = (
                    "measured"
                    if len(point_samples) >= args.min_samples
                    and len(point_workloads) >= args.min_workloads
                    else "low_confidence"
                )
                context_points.append(
                    {
                        **(
                            {"latency_context": context}
                            if context is not None
                            else {}
                        ),
                        "sample_count": len(point_samples),
                        "workload_count": len(point_workloads),
                        "workload_ids": sorted(point_workloads),
                        "confidence": point_confidence,
                        **_summary(point_samples),
                    }
                )
            if not context_points:
                continue
            conditioned = next(iter(contexts[key])) != ""
            confidence = (
                "measured"
                if all(point["confidence"] == "measured" for point in context_points)
                else "low_confidence"
            )
            low_confidence += confidence == "low_confidence"
            all_workloads = sorted(
                {
                    workload
                    for point in context_points
                    for workload in point["workload_ids"]
                }
            )
            group = {
                "kernel_shape_key": key,
                "signature": groups[key],
                "sample_count": sum(point["sample_count"] for point in context_points),
                "workload_count": len(all_workloads),
                "workload_ids": all_workloads,
                "observed_func_ids": sorted(func_ids[key]),
                "observed_subslots": sorted(subslots[key]),
                "confidence": confidence,
            }
            if conditioned:
                conditioned_point_count += len(context_points)
                group["duration_conditioning"] = {
                    "method": "exact_adapter_latency_context_v1",
                    "selection": "exact_only",
                    "points": context_points,
                }
            else:
                group.update(
                    {
                        name: value
                        for name, value in context_points[0].items()
                        if name not in {"workload_ids", "workload_count", "confidence"}
                    }
                )
            output_groups.append(group)
    except (ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    reliable = bool(output_groups) and low_confidence == 0
    if not reliable and not args.allow_incomplete:
        print(
            f"error: kernel model has {low_confidence} low-confidence shape groups",
            file=sys.stderr,
        )
        return 3
    args.output.mkdir(parents=True, exist_ok=True)
    interpolation_kernel_names: list[str] = []
    required_latency_context_kernels = sorted(
        {
            str(group["signature"]["kernel_name"])
            for group in output_groups
            if "duration_conditioning" in group
        }
    )
    if args.enable_collinear_shape_interpolation:
        shape_counts: dict[str, int] = defaultdict(int)
        for group in output_groups:
            if "duration_conditioning" not in group:
                shape_counts[str(group["signature"]["kernel_name"])] += 1
        interpolation_kernel_names = sorted(
            name for name, count in shape_counts.items() if count >= 2
        )
    manifest = {
        "schema_version": 1,
        "kind": "pypto_kernel_latency_model",
        "producer": "fit_kernel_latency_models",
        "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
        "status": "baseline" if reliable else "incomplete",
        "thermal_risk": thermal_risk,
        "temperature_risk_threshold_c": args.temperature_risk_threshold_c,
        "max_temperature_span_c": args.max_temperature_span_c,
        "environment_audit": audit,
        "source_manifests": source_manifests,
        "excluded_kernel_names": sorted(excluded_kernel_names),
        "excluded_sample_counts": dict(sorted(excluded_sample_counts.items())),
        "kernel_shape_count": len(output_groups),
        "conditioned_point_count": conditioned_point_count,
        "required_latency_context_kernels": required_latency_context_kernels,
        "latency_context_contract": {
            "method": "exact_adapter_latency_context_v1",
            "selection": "exact_only",
            "required_kernels": required_latency_context_kernels,
        },
        "low_confidence_shape_count": low_confidence,
        "groups": output_groups,
        "shape_interpolation": {
            "method": "collinear_ordered_input_shapes_linear_v1",
            "kernel_names": interpolation_kernel_names,
            "identity_contract": "kernel_name_and_ordered_input_shapes_only",
            "extrapolation": "rejected",
        },
    }
    write_json(args.output / "kernel_model_manifest.json", manifest)
    write_json(
        args.output / "coverage.json",
        {
            "schema_version": 1,
            "excluded_kernel_names": sorted(excluded_kernel_names),
            "excluded_sample_counts": dict(sorted(excluded_sample_counts.items())),
            "kernel_shape_count": len(output_groups),
            "conditioned_point_count": conditioned_point_count,
            "required_latency_context_kernels": required_latency_context_kernels,
            "low_confidence_shape_count": low_confidence,
            "strict_ready": reliable,
            "thermal_risk": thermal_risk,
        },
    )
    print(args.output / "kernel_model_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
