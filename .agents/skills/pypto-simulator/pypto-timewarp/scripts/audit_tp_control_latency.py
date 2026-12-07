#!/usr/bin/env python3
"""Audit TP protocol kernel latencies before virtual-time modeling."""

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

TP_WAIT_KERNELS = frozenset({"tp_wait", "tp_wait_0"})
TP_REUSE_KERNELS = frozenset({"tp_reuse", "tp_reuse_0"})
TP_SERVICE_KERNELS = frozenset(
    {
        "tp_publish",
        "tp_publish_0",
        "tp_ready",
        "tp_ready_0",
        "tp_reduce",
        "tp_reduce_0",
        "tp_release",
        "tp_release_0",
    }
)
TP_KERNELS = TP_WAIT_KERNELS | TP_REUSE_KERNELS | TP_SERVICE_KERNELS
TP_PHASE_DURATION_KEYS = frozenset(
    {"reuse_service_us", "publish_us", "ready_us", "reduce_us", "release_us"}
)


def _validated_tp_rank_inputs(rank_inputs: dict[int, dict[str, float]]) -> dict[int, dict[str, float]]:
    if set(rank_inputs) != {0, 1}:
        raise ValueError("TP2 virtualization requires exactly ranks 0 and 1")
    result: dict[int, dict[str, float]] = {}
    for rank, raw in rank_inputs.items():
        if set(raw) != TP_PHASE_DURATION_KEYS | {"predecessor_finish_us"}:
            raise ValueError(f"rank {rank} has invalid TP phase fields: {sorted(raw)}")
        values = {name: float(value) for name, value in raw.items()}
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError(f"rank {rank} has an invalid TP phase duration")
        result[rank] = values
    return result


def virtualize_tp_collective_by_task(
    rank_inputs: dict[int, dict[str, float]],
) -> dict[str, Any]:
    """Model local publish, a zero-duration rendezvous, then local reduce."""
    values = _validated_tp_rank_inputs(rank_inputs)
    ready_finishes = {
        rank: row["predecessor_finish_us"]
        + row["reuse_service_us"]
        + row["publish_us"]
        + row["ready_us"]
        for rank, row in values.items()
    }
    wait_finish = max(ready_finishes.values())
    rank_finishes = {
        rank: wait_finish + row["reduce_us"] + row["release_us"]
        for rank, row in values.items()
    }
    return {
        "strategy": "task_virtualized_tp_wait_frontier_merge",
        "ready_finish_us_by_rank": ready_finishes,
        "wait_finish_us": wait_finish,
        "rank_finish_us": rank_finishes,
        "collective_finish_us": max(rank_finishes.values()),
    }


def virtualize_tp_collective_as_group(
    rank_inputs: dict[int, dict[str, float]],
) -> dict[str, Any]:
    """Collapse both rank protocols into one atomic group-level event."""
    values = _validated_tp_rank_inputs(rank_inputs)
    start = max(row["predecessor_finish_us"] for row in values.values())
    durations = {
        rank: sum(row[name] for name in TP_PHASE_DURATION_KEYS)
        for rank, row in values.items()
    }
    finish = start + max(durations.values())
    return {
        "strategy": "group_level_tp_collective",
        "collective_start_us": start,
        "modeled_duration_us_by_rank": durations,
        "collective_finish_us": finish,
        "rank_finish_us": {0: finish, 1: finish},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _quantile(ordered: list[float], fraction: float) -> float:
    if not ordered:
        raise ValueError("cannot summarize empty samples")
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _summary(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    median = _quantile(ordered, 0.50)
    tail_threshold = 5.0 * median
    return {
        "sample_count": len(ordered),
        "min_duration_us": ordered[0],
        "median_duration_us": median,
        "mean_duration_us": statistics.mean(ordered),
        "rms_duration_us": math.sqrt(statistics.mean(value * value for value in ordered)),
        "p95_duration_us": _quantile(ordered, 0.95),
        "p99_duration_us": _quantile(ordered, 0.99),
        "max_duration_us": ordered[-1],
        "tail_threshold_us": tail_threshold,
        "samples_above_5x_median": sum(value > tail_threshold for value in ordered),
        "fraction_above_5x_median": sum(value > tail_threshold for value in ordered)
        / len(ordered),
    }


def _classification(kernel_name: str) -> dict[str, Any]:
    if kernel_name in TP_WAIT_KERNELS:
        return {
            "latency_role": "rendezvous_wait",
            "service_fit_eligible": False,
            "reason": "rendezvous_wait_invalid_for_service_fit",
            "virtualization": "zero_duration_cross_rank_frontier_merge",
        }
    if kernel_name in TP_REUSE_KERNELS:
        return {
            "latency_role": "cross_epoch_reuse_gate",
            "service_fit_eligible": False,
            "reason": "contains_twait_requires_service_wait_decomposition",
            "virtualization": "previous_release_frontier_merge_plus_uncontended_service",
        }
    return {
        "latency_role": "tp_local_service",
        "service_fit_eligible": True,
        "reason": "candidate_exact_context_service_latency",
        "virtualization": "modeled_duration",
    }


def audit(manifest_paths: list[Path]) -> dict[str, Any]:
    samples: dict[str, list[float]] = defaultdict(list)
    workloads: dict[str, set[str]] = defaultdict(set)
    sources = []
    for raw_path in manifest_paths:
        path = raw_path.resolve(strict=True)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("performance_contract") != (
            "duration_by_kernel_name_and_ordered_input_shapes"
        ):
            raise ValueError(f"invalid kernel profile manifest: {path}")
        source_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sources.append({"path": str(path), "sha256": source_digest})
        for item in payload.get("kernel_samples", []):
            signature = item.get("signature", {})
            kernel_name = str(signature.get("kernel_name", ""))
            if kernel_name not in TP_KERNELS:
                continue
            values = [float(value) for value in item.get("duration_samples_us", [])]
            if not values or any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"invalid TP duration samples in {path}: {kernel_name}")
            samples[kernel_name].extend(values)
            workloads[kernel_name].add(str(item.get("workload_id", "")))
    missing_protocol_classes = sorted(
        name for name in TP_WAIT_KERNELS | TP_REUSE_KERNELS if not samples.get(name)
    )
    if missing_protocol_classes:
        raise ValueError(f"missing TP protocol samples: {missing_protocol_classes}")
    kernels = []
    for kernel_name in sorted(samples):
        kernels.append(
            {
                "kernel_name": kernel_name,
                "workload_count": len(workloads[kernel_name]),
                **_classification(kernel_name),
                **_summary(samples[kernel_name]),
            }
        )
    return {
        "schema_version": 1,
        "kind": "tp_control_latency_audit",
        "strict_ready": True,
        "source_manifests": sources,
        "kernel_count": len(kernels),
        "kernels": kernels,
        "conclusions": {
            "tp_wait_duration_samples_valid_for_service_fit": False,
            "tp_reuse_duration_samples_valid_without_decomposition": False,
            "group_collective_requires_cross_rank_occurrence_pairing": True,
            "task_virtualization_requires_tp_wait_frontier_merge": True,
        },
    }


def main() -> int:
    args = parse_args()
    try:
        result = audit(args.manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
