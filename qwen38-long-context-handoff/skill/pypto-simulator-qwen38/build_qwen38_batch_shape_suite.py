#!/usr/bin/env python3
"""Build exact homogeneous Qwen3.8 batch-shape profile inputs and suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _bucket(batch: int) -> int:
    return next(value for value in (1, 4, 16, 32) if batch <= value)


def _slot_signature(
    batch: int,
    *,
    phase: str,
    tokens: int,
    position: int,
    completes_prefill: bool,
) -> list[dict[str, Any]]:
    return [
        {
            "slot_index": index,
            "phase": phase,
            "token_count": tokens,
            "position": position,
            "end_position": position + tokens,
            "completes_prefill": completes_prefill,
            "sampling": "greedy",
            "state_slot": index,
        }
        for index in range(batch)
    ]


def _features(
    batch: int,
    *,
    phase: str,
    tokens: int,
    position: int,
    completes_prefill: bool,
) -> dict[str, Any]:
    bucket = _bucket(batch)
    actual_rows = batch * tokens
    allocated_rows = max(16, ((actual_rows + 15) // 16) * 16)
    return {
        "program": "target",
        "tp_world_size": 2,
        "mtp_tokens": 0,
        "prefix_cache": False,
        "sampling": "greedy",
        "phase": phase,
        "request_bucket": bucket,
        "effective_batch": batch,
        "actual_rows": actual_rows,
        "allocated_rows": allocated_rows,
        "max_request_tokens": tokens,
        "max_position": position + tokens,
        "decision_rows": max(16, 4 * bucket),
        "batch_shape_schema": 2,
        "slot_signature": _slot_signature(
            batch,
            phase=phase,
            tokens=tokens,
            position=position,
            completes_prefill=completes_prefill,
        ),
    }


def _latency_features(
    batch: int,
    *,
    phase: str,
    tokens: int,
    position: int,
    completes_prefill: bool,
) -> dict[str, Any]:
    return {
        "program": "target",
        "tp_world_size": 2,
        "mtp_tokens": 0,
        "prefix_cache": False,
        "sampling": "greedy",
        "phase": phase,
        "request_bucket": _bucket(batch),
        "effective_batch": batch,
        "decision_rows": max(16, 4 * _bucket(batch)),
        "shape_kind": "homogeneous",
        "tokens_per_slot": tokens,
        "position": position,
        "completes_prefill": completes_prefill,
        "state_slot_layout": "dense_zero_based",
    }


def _write_new(path: Path, value: Any) -> str:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("ascii")
    if path.exists():
        raise FileExistsError(f"refusing existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, action="append", required=True)
    parser.add_argument(
        "--input-tokens",
        type=int,
        action="append",
        help="repeatable request input-length anchor",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        help="legacy single input-length anchor; mutually exclusive with --input-tokens",
    )
    parser.add_argument("--output-tokens", type=int, default=2)
    parser.add_argument("--prompt-token-id", type=int, default=85)
    parser.add_argument("--model", default="qwen3.8-27B")
    parser.add_argument("--profiles-per-cell", type=int, default=3)
    args = parser.parse_args()
    batches = sorted(set(args.batch))
    if any(batch not in {1, 2, 4, 8, 16} for batch in batches):
        parser.error("batch anchors must be selected from 1,2,4,8,16")
    if args.input_tokens and args.prompt_tokens is not None:
        parser.error("use either --input-tokens or --prompt-tokens")
    input_tokens = sorted(set(args.input_tokens or [args.prompt_tokens or 8]))
    if any(value < 1 for value in input_tokens):
        parser.error("input-token anchors must be positive")
    if any(value + args.output_tokens > 512 for value in input_tokens):
        parser.error("input plus output tokens must fit max_model_len=512")
    if args.output_tokens < 2:
        parser.error("output must be at least two tokens")
    if args.profiles_per_cell < 3:
        parser.error("profiles-per-cell must be at least three")

    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    points_by_shape: dict[str, dict[str, Any]] = {}
    inputs = []
    for batch in batches:
        for input_length in input_tokens:
            requests = [
                {
                    "model": args.model,
                    "prompt": [args.prompt_token_id] * input_length,
                    "max_tokens": args.output_tokens,
                    "temperature": 0,
                    "top_p": 1,
                    "ignore_eos": True,
                    "return_token_ids": True,
                    "stream": False,
                }
                for _ in range(batch)
            ]
            request_path = (
                output
                / "requests"
                / f"batch{batch}-input{input_length}-output{args.output_tokens}.json"
            )
            request_sha = _write_new(
                request_path,
                {
                    "schema_version": 1,
                    "batch_shape_identity": "qwen38-v2",
                    "input_tokens": input_length,
                    "requests": requests,
                },
            )
            input_record = {
                "batch": batch,
                "input_tokens": input_length,
                "request_file": str(request_path),
                "request_file_sha256": request_sha,
                "request_concurrency": batch,
                "admission_target": batch if batch > 1 else 0,
            }
            inputs.append(input_record)
            chunks = (
                [(input_length, 0, True)]
                if input_length <= 32
                else [(32, 0, False), (input_length - 32, 32, True)]
            )
            dispatch_ordinal = 1
            for tokens, position, completes_prefill in chunks:
                features = _features(
                    batch,
                    phase="prefill",
                    tokens=tokens,
                    position=position,
                    completes_prefill=completes_prefill,
                )
                key = json.dumps(features, sort_keys=True, separators=(",", ":"))
                point = points_by_shape.setdefault(
                    key,
                    {
                        "id": (
                            f"batch{batch}-prefill-p{position}-t{tokens}-"
                            f"complete{int(completes_prefill)}"
                        ),
                        "program": "target",
                        "features": features,
                        "latency_features": _latency_features(
                            batch,
                            phase="prefill",
                            tokens=tokens,
                            position=position,
                            completes_prefill=completes_prefill,
                        ),
                        "interpolation_axes": ["tokens_per_slot"],
                        "profiles_required": args.profiles_per_cell,
                        "profile_sources": [],
                    },
                )
                point["profile_sources"].append(
                    {
                        **input_record,
                        "capture_dispatch_ordinal": dispatch_ordinal,
                    }
                )
                dispatch_ordinal += 1
            features = _features(
                batch,
                phase="decode",
                tokens=1,
                position=input_length,
                completes_prefill=False,
            )
            key = json.dumps(features, sort_keys=True, separators=(",", ":"))
            point = points_by_shape.setdefault(
                key,
                {
                    "id": f"batch{batch}-decode-p{input_length}-t1",
                    "program": "target",
                    "features": features,
                    "latency_features": _latency_features(
                        batch,
                        phase="decode",
                        tokens=1,
                        position=input_length,
                        completes_prefill=False,
                    ),
                    "interpolation_axes": ["position"],
                    "profiles_required": args.profiles_per_cell,
                    "profile_sources": [],
                },
            )
            point["profile_sources"].append(
                {
                    **input_record,
                    "capture_dispatch_ordinal": dispatch_ordinal,
                }
            )
    points = sorted(points_by_shape.values(), key=lambda point: point["id"])
    suite = {
        "schema_version": 1,
        "suite_kind": "exact_batch_shape_profile",
        "model": args.model,
        "batch_shape_identity": "qwen38-v2",
        "latency_coordinates_exclude": [
            "arrival_mode",
            "arrival_offset",
            "qps",
            "client_concurrency",
            "client_queue",
        ],
        "runtime_domain": {
            "tp": 2,
            "dp": 1,
            "ep": 1,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "max_model_len": 512,
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 16,
            "long_prefill_token_threshold": 0,
        },
        "input_length_matrix": {
            "power_of_two_anchors": [
                value for value in input_tokens if value & (value - 1) == 0
            ],
            "chunk_boundary_anchors": [
                value for value in input_tokens if value & (value - 1) != 0
            ],
            "maximum": max(input_tokens),
        },
        "interpolation_policy": {
            "batch_axis": "exact_only",
            "prefill_axes": ["tokens_per_slot"],
            "decode_axes": ["position"],
            "categorical_guards": [
                "program",
                "tp_world_size",
                "mtp_tokens",
                "prefix_cache",
                "sampling",
                "phase",
                "request_bucket",
                "effective_batch",
                "decision_rows",
                "shape_kind",
                "completes_prefill",
                "state_slot_layout",
            ],
            "derived_audit_fields": [
                "actual_rows",
                "allocated_rows",
                "max_request_tokens",
                "max_position",
                "slot_signature",
            ],
            "allow_extrapolation": False,
            "require_complete_cell": True,
            "require_withheld_non_anchor_bracket_error_pct": 5.0,
        },
        "inputs": inputs,
        "points": points,
    }
    suite_path = output / "shape-suite.json"
    suite_sha = _write_new(suite_path, suite)
    print(
        json.dumps(
            {
                "output": str(output),
                "shape_suite": str(suite_path),
                "shape_suite_sha256": suite_sha,
                "point_count": len(points),
                "profile_workloads_required": len(points) * args.profiles_per_cell,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
