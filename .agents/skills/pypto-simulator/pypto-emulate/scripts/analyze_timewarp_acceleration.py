#!/usr/bin/env python3
"""Measure timewarp replay acceleration without feeding wall time into the model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _load_trace(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"trace line {number} is not an object")
        events.append(value)
    if not events:
        raise ValueError("timewarp trace is empty")
    return events


def _positive_number(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return number


def _request_identity(workload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    records = workload.get("requests")
    if not isinstance(records, list) or not records:
        raise ValueError("workload has no measured requests")
    requests: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not isinstance(record.get("request"), dict):
            raise ValueError(f"workload request record {index} is malformed")
        requests.append(record["request"])
    encoded = json.dumps(requests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), requests


def _execution(workload: dict[str, Any], label: str) -> tuple[float, int]:
    execution = workload.get("request_execution")
    if not isinstance(execution, dict):
        raise ValueError(f"{label} has no request_execution record")
    phase_wall_ms = _positive_number(execution.get("phase_wall_ms"), f"{label} phase_wall_ms")
    concurrency = int(execution.get("requested_concurrency", 0))
    if concurrency <= 0:
        raise ValueError(f"{label} requested_concurrency must be positive")
    return phase_wall_ms, concurrency


def _measurement_horizon(events: list[dict[str, Any]]) -> dict[str, int]:
    begins = [index for index, event in enumerate(events) if event.get("event") == "measurement_begin"]
    if not begins:
        raise ValueError("timewarp trace has no measurement_begin event")
    measured = events[begins[-1] :]
    begin = measured[0]
    begin_wall = int(begin.get("wall_ns", 0))
    begin_virtual = int(begin.get("virtual_ns", 0))
    if begin_wall <= 0 or begin_virtual <= 0:
        raise ValueError("measurement_begin lacks valid wall_ns or virtual_ns")

    wall_values = [int(event["wall_ns"]) for event in measured if "wall_ns" in event]
    virtual_values = [begin_virtual]
    for event in measured:
        for key in ("virtual_ns", "finish_ns", "deadline_ns"):
            if key in event:
                virtual_values.append(int(event[key]))
    wall_horizon = max(wall_values) - begin_wall
    virtual_horizon = max(virtual_values) - begin_virtual
    if wall_horizon <= 0 or virtual_horizon <= 0:
        raise ValueError("timewarp measurement horizons must be positive")

    return {
        "wall_horizon_ns": wall_horizon,
        "virtual_horizon_ns": virtual_horizon,
        "jumped_ns": sum(int(event.get("jumped_ns", 0)) for event in measured),
        "deadline_overrun_count": sum(int(event.get("overrun_ns", 0)) > 0 for event in measured),
        "deadline_overrun_max_ns": max(
            (int(event.get("overrun_ns", 0)) for event in measured), default=0
        ),
    }


def analyze(
    native: dict[str, Any],
    timewarp: dict[str, Any],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    native_identity, native_requests = _request_identity(native)
    timewarp_identity, timewarp_requests = _request_identity(timewarp)
    if native_identity != timewarp_identity or native_requests != timewarp_requests:
        raise ValueError("native and timewarp measured request identities differ")

    native_phase_ms, native_concurrency = _execution(native, "native workload")
    timewarp_phase_ms, timewarp_concurrency = _execution(timewarp, "timewarp workload")
    if native_concurrency != timewarp_concurrency:
        raise ValueError("native and timewarp requested concurrency differs")

    native_total_ms = _positive_number(native.get("wall_duration_ms"), "native wall_duration_ms")
    timewarp_total_ms = _positive_number(
        timewarp.get("wall_duration_ms"), "timewarp wall_duration_ms"
    )
    horizon = _measurement_horizon(trace)
    evidence_eligible = bool(native.get("evidence_eligible")) and bool(
        timewarp.get("evidence_eligible")
    )
    strict_eligible = evidence_eligible and horizon["deadline_overrun_count"] == 0

    return {
        "schema_version": 1,
        "kind": "pypto_timewarp_acceleration",
        "status": "strict_eligible" if strict_eligible else "diagnostic_only",
        "request_identity_sha256": native_identity,
        "request_count": len(native_requests),
        "requested_concurrency": native_concurrency,
        "durations_ms": {
            "native_workload_makespan": native_phase_ms,
            "timewarp_workload_makespan": timewarp_phase_ms,
            "native_cold_total": native_total_ms,
            "timewarp_cold_total": timewarp_total_ms,
            "timewarp_trace_wall_horizon": horizon["wall_horizon_ns"] / 1e6,
            "timewarp_virtual_horizon": horizon["virtual_horizon_ns"] / 1e6,
            "timewarp_modeled_jump": horizon["jumped_ns"] / 1e6,
        },
        "acceleration": {
            "native_over_timewarp_workload": native_phase_ms / timewarp_phase_ms,
            "native_over_timewarp_cold_total": native_total_ms / timewarp_total_ms,
            "virtual_horizon_over_trace_wall": (
                horizon["virtual_horizon_ns"] / horizon["wall_horizon_ns"]
            ),
        },
        "deadline_overrun_count": horizon["deadline_overrun_count"],
        "deadline_overrun_max_ns": horizon["deadline_overrun_max_ns"],
        "native_evidence_eligible": bool(native.get("evidence_eligible")),
        "timewarp_evidence_eligible": bool(timewarp.get("evidence_eligible")),
        "wall_timing_role": "post_run_efficiency_evidence_only",
        "native_wall_timing_used_by_duration_model": False,
        "timewarp_wall_timing_used_by_virtual_clock": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-workload", type=Path, required=True)
    parser.add_argument("--timewarp-workload", type=Path, required=True)
    parser.add_argument("--timewarp-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing existing output: {args.output}")
    try:
        result = analyze(
            _load_json(args.native_workload),
            _load_json(args.timewarp_workload),
            _load_trace(args.timewarp_trace),
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
