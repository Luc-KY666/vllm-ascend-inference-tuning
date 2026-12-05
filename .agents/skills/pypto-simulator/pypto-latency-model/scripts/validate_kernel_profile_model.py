#!/usr/bin/env python3
"""Validate a kernel-shape latency model against withheld kernel profiles."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from kernel_shape_latency import KernelShapeResolutionError, resolve_kernel_shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--profile", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def main() -> int:
    args = parse_args()
    try:
        model = json.loads(args.model.read_text(encoding="utf-8"))
        if model.get("kind") != "pypto_kernel_latency_model":
            raise ValueError("model is not a kernel latency model")
        measured: dict[tuple[str, str], list[float]] = defaultdict(list)
        signatures: dict[str, dict[str, Any]] = {}
        latency_contexts: dict[tuple[str, str], dict[str, Any] | None] = {}
        invocation_counts: dict[tuple[str, str], int] = defaultdict(int)
        source_profiles = []
        for path in args.profile:
            profile = json.loads(path.read_text(encoding="utf-8"))
            if profile.get("kind") != "pypto_kernel_profile":
                raise ValueError(f"not a kernel profile: {path}")
            source_profiles.append(str(path.resolve()))
            for item in profile["kernel_samples"]:
                key = str(item["kernel_shape_key"])
                context = item.get("latency_context")
                if context is not None and (
                    not isinstance(context, dict) or not context
                ):
                    raise ValueError(f"invalid kernel latency context: {key}")
                context_key = (
                    "" if context is None else json.dumps(context, sort_keys=True, separators=(",", ":"))
                )
                point_key = (key, context_key)
                measured[point_key].extend(
                    float(value) for value in item["duration_samples_us"]
                )
                latency_contexts[point_key] = context
                signature = item.get("signature")
                if not isinstance(signature, dict):
                    raise ValueError(f"kernel sample has no signature: {key}")
                if key in signatures and signatures[key] != signature:
                    raise ValueError(f"conflicting kernel signature: {key}")
                signatures[key] = signature
                invocation_counts[point_key] += int(item.get("invocation_count", 0))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    missing: list[str] = []
    resolved: dict[tuple[str, str], dict[str, Any]] = {}
    for point_key in measured:
        key, context_key = point_key
        try:
            resolved[point_key] = resolve_kernel_shape(
                model,
                signatures[key],
                "median",
                latency_contexts[point_key],
            )
        except KernelShapeResolutionError:
            missing.append(key if not context_key else f"{key}:{context_key}")
    missing.sort()
    records: list[dict[str, Any]] = []
    for point_key in sorted(set(measured) & set(resolved)):
        key, _ = point_key
        if not measured[point_key]:
            continue
        observed = float(statistics.median(measured[point_key]))
        predicted = float(resolved[point_key]["duration_us"])
        relative = abs(predicted - observed) / observed if observed > 0 else math.inf
        records.append(
            {
                "kernel_shape_key": key,
                "measured_median_duration_us": observed,
                "predicted_median_duration_us": predicted,
                "absolute_relative_error": relative,
                "latency_context": latency_contexts[point_key],
                "sample_count": len(measured[point_key]),
                "invocation_count": invocation_counts[point_key],
                "prediction_method": resolved[point_key]["method"],
                "source_kernel_shape_keys": resolved[point_key][
                    "source_kernel_shape_keys"
                ],
            }
        )
    errors = [record["absolute_relative_error"] for record in records]
    weighted_numerator = sum(
        abs(record["predicted_median_duration_us"] - record["measured_median_duration_us"])
        * record["invocation_count"]
        for record in records
    )
    measured_weighted_total = sum(
        record["measured_median_duration_us"] * record["invocation_count"]
        for record in records
    )
    predicted_weighted_total = sum(
        record["predicted_median_duration_us"] * record["invocation_count"]
        for record in records
    )
    high_error_measured_total = sum(
        record["measured_median_duration_us"] * record["invocation_count"]
        for record in records
        if record["absolute_relative_error"] > 0.05
    )
    report = {
        "schema_version": 1,
        "kind": "kernel_shape_holdout_validation",
        "model": str(args.model.resolve()),
        "source_profiles": source_profiles,
        "kernel_shape_count": len(records),
        "missing_kernel_shape_keys": missing,
        "complete": bool(records) and not missing,
        "absolute_relative_error": {
            "median": _quantile(errors, 0.50) if errors else None,
            "p90": _quantile(errors, 0.90) if errors else None,
            "p95": _quantile(errors, 0.95) if errors else None,
            "max": max(errors) if errors else None,
            "duration_weighted": (
                weighted_numerator / measured_weighted_total
                if measured_weighted_total > 0
                else None
            ),
            "signed_duration_weighted": (
                (predicted_weighted_total - measured_weighted_total)
                / measured_weighted_total
                if measured_weighted_total > 0
                else None
            ),
            "high_error_measured_duration_share": (
                high_error_measured_total / measured_weighted_total
                if measured_weighted_total > 0
                else None
            ),
        },
        "invocation_weighted_duration_us": {
            "measured": measured_weighted_total,
            "predicted": predicted_weighted_total,
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)
    return 0 if report["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
