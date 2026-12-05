#!/usr/bin/env python3
"""Fail closed unless a profile captured the requested Qwen3.8 target dispatch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--query-tokens", type=int, required=True)
    parser.add_argument("--prefix-tokens", type=int, required=True)
    parser.add_argument("--phase", choices=("prefill", "decode"), required=True)
    parser.add_argument("--expected-ordinal", type=int, required=True)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected a JSON object at {path}:{line_number}")
        rows.append(value)
    return rows


def audit_capture(
    direct: dict[str, Any],
    dispatches: list[dict[str, Any]],
    *,
    batch: int,
    query_tokens: int,
    prefix_tokens: int,
    phase: str,
    expected_ordinal: int,
) -> dict[str, Any]:
    errors: list[str] = []
    expected_end = prefix_tokens + query_tokens
    expected_completes = phase == "prefill"

    if direct.get("status") != "complete":
        errors.append("direct run is not complete")
    shape = direct.get("shape")
    expected_shape = {
        "batch": batch,
        "query_tokens": query_tokens,
        "prefix_tokens": prefix_tokens,
        "phase": phase,
    }
    if shape != expected_shape:
        errors.append(f"direct shape mismatch: {shape!r} != {expected_shape!r}")
    if direct.get("target_dispatch_ordinal") != expected_ordinal:
        errors.append("direct target dispatch ordinal mismatch")

    target_slots = direct.get("target_slots")
    if not isinstance(target_slots, list) or len(target_slots) != batch:
        errors.append("direct target slots do not match the requested batch")
    else:
        for index, slot in enumerate(target_slots):
            if not isinstance(slot, dict):
                errors.append(f"direct target slot {index} is not an object")
                continue
            expected = {
                "phase": phase,
                "position": prefix_tokens,
                "tokens": query_tokens,
                "completes_prefill": expected_completes,
            }
            observed = {name: slot.get(name) for name in expected}
            if observed != expected:
                errors.append(f"direct target slot {index} mismatch: {observed!r}")

    captured = [
        row
        for row in dispatches
        if row.get("program") == "target" and row.get("captured") is True
    ]
    if len(captured) != 1:
        errors.append(f"expected exactly one captured target dispatch, found {len(captured)}")
        captured_row: dict[str, Any] = {}
    else:
        captured_row = captured[0]
        if captured_row.get("dispatch_ordinal") != expected_ordinal:
            errors.append("captured target dispatch ordinal mismatch")
        capture_dirs = captured_row.get("capture_dirs")
        if not isinstance(capture_dirs, list) or not capture_dirs:
            errors.append("captured target dispatch has no capture directories")
        features = captured_row.get("features")
        if not isinstance(features, dict):
            errors.append("captured target dispatch has no feature object")
        else:
            expected_features = {
                "phase": phase,
                "effective_batch": batch,
                "actual_rows": batch * query_tokens,
                "max_request_tokens": query_tokens,
                "max_position": expected_end,
            }
            observed = {name: features.get(name) for name in expected_features}
            if observed != expected_features:
                errors.append(f"captured feature mismatch: {observed!r}")
            signature = features.get("slot_signature")
            if not isinstance(signature, list) or len(signature) != batch:
                errors.append("captured slot signature does not match the requested batch")
            else:
                for index, slot in enumerate(signature):
                    expected = {
                        "slot_index": index,
                        "phase": phase,
                        "token_count": query_tokens,
                        "position": prefix_tokens,
                        "end_position": expected_end,
                        "completes_prefill": expected_completes,
                        "sampling": "greedy",
                        "state_slot": index,
                    }
                    if slot != expected:
                        errors.append(f"captured slot signature {index} mismatch: {slot!r}")

    return {
        "schema_version": 1,
        "kind": "qwen38_profile_capture_audit",
        "status": "accepted" if not errors else "rejected",
        "expected": {
            **expected_shape,
            "target_dispatch_ordinal": expected_ordinal,
            "end_position": expected_end,
        },
        "captured_dispatch_ordinal": captured_row.get("dispatch_ordinal"),
        "errors": errors,
    }


def main() -> int:
    args = parse_args()
    output = args.run_dir / "profile_capture_audit.json"
    try:
        report = audit_capture(
            _read_json(args.run_dir / "direct-run.json"),
            _read_jsonl(args.run_dir / "standalone_dispatches.jsonl"),
            batch=args.batch,
            query_tokens=args.query_tokens,
            prefix_tokens=args.prefix_tokens,
            phase=args.phase,
            expected_ordinal=args.expected_ordinal,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        report = {
            "schema_version": 1,
            "kind": "qwen38_profile_capture_audit",
            "status": "rejected",
            "errors": [str(error)],
        }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(output)
    if report["status"] != "accepted":
        for error in report["errors"]:
            print(f"error: {error}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
