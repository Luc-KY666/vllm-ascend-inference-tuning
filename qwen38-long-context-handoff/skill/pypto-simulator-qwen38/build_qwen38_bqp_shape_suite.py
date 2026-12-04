#!/usr/bin/env python3
"""Build the strict Qwen3.8 BxQxP shape suite for threshold-32 profiling."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

BATCHES = (1, 2, 4, 8, 16)
QUERIES = (1, 2, 4, 8, 16, 32)
BASE_PREFIXES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)


def _bucket(batch: int) -> int:
    return next(value for value in (1, 4, 16, 32) if batch <= value)


def prefix_anchors(query_tokens: int, max_context_tokens: int = 510) -> list[int]:
    if query_tokens < 1 or query_tokens > max_context_tokens:
        raise ValueError("query tokens must fit the context")
    maximum = max_context_tokens - query_tokens
    values = {value for value in BASE_PREFIXES if value <= maximum}
    values.update({0, maximum})
    block_count = math.ceil(max_context_tokens / 128)
    for block in range(1, block_count + 1):
        lower = max(0, (block - 1) * 128 - query_tokens + 1)
        upper = min(maximum, block * 128 - query_tokens)
        if lower <= upper:
            values.update({lower, upper})
    return sorted(values)


def _slot_signature(
    batch: int, query_tokens: int, prefix_tokens: int, phase: str
) -> list[dict[str, Any]]:
    return [
        {
            "slot_index": index,
            "phase": phase,
            "token_count": query_tokens,
            "position": prefix_tokens,
            "end_position": prefix_tokens + query_tokens,
            "completes_prefill": phase == "prefill",
            "sampling": "greedy",
            "state_slot": index,
        }
        for index in range(batch)
    ]


def exact_features(
    batch: int, query_tokens: int, prefix_tokens: int, phase: str
) -> dict[str, Any]:
    bucket = _bucket(batch)
    actual_rows = batch * query_tokens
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
        "allocated_rows": max(16, ((actual_rows + 15) // 16) * 16),
        "max_request_tokens": query_tokens,
        "max_position": prefix_tokens + query_tokens,
        "decision_rows": max(16, 4 * bucket),
        "batch_shape_schema": 2,
        "prefill_chunk_limit": 32,
        "slot_signature": _slot_signature(
            batch, query_tokens, prefix_tokens, phase
        ),
    }


def latency_features(
    batch: int, query_tokens: int, prefix_tokens: int, phase: str
) -> dict[str, Any]:
    bucket = _bucket(batch)
    return {
        "program": "target",
        "tp_world_size": 2,
        "mtp_tokens": 0,
        "prefix_cache": False,
        "sampling": "greedy",
        "phase": phase,
        "request_bucket": bucket,
        "effective_batch": batch,
        "decision_rows": max(16, 4 * bucket),
        "prefill_chunk_limit": 32,
        "shape_kind": "homogeneous",
        "tokens_per_slot": query_tokens,
        "position": prefix_tokens,
        "kv_block_count": (prefix_tokens + query_tokens + 127) // 128,
        "completes_prefill": phase == "prefill",
        "state_slot_layout": "dense_zero_based",
    }


def _sha256_json(value: Any) -> tuple[bytes, str]:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("ascii")
    return encoded, hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, action="append")
    parser.add_argument("--query-tokens", type=int, action="append")
    parser.add_argument("--max-context-tokens", type=int, default=510)
    parser.add_argument(
        "--interpolate-query-tokens",
        action="store_true",
        help=(
            "declare tokens_per_slot as a numeric interpolation axis; query values "
            "not listed in --query-tokens remain validation-only holdouts"
        ),
    )
    parser.add_argument("--profiles-per-cell", type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    batches = sorted(set(args.batch or BATCHES))
    queries = sorted(set(args.query_tokens or QUERIES))
    if any(value not in BATCHES for value in batches):
        parser.error("batch anchors must be selected from 1,2,4,8,16")
    if any(value not in QUERIES for value in queries):
        parser.error("query anchors must be selected from 1,2,4,8,16,32")
    if args.max_context_tokens > 510 or args.max_context_tokens < max(queries):
        parser.error("max-context-tokens must be in [max(query), 510]")
    if args.profiles_per_cell < 3:
        parser.error("profiles-per-cell must be at least three")
    if args.interpolate_query_tokens and len(queries) < 2:
        parser.error("query interpolation requires at least two measured query anchors")

    point_interpolation_axes = ["position"]
    if args.interpolate_query_tokens:
        point_interpolation_axes.append("tokens_per_slot")

    points = []
    for batch in batches:
        for query in queries:
            for prefix in prefix_anchors(query, args.max_context_tokens):
                for phase in ("prefill", "decode"):
                    if phase == "decode" and (query != 1 or prefix == 0):
                        continue
                    point_id = f"b{batch}-q{query}-p{prefix}-{phase}"
                    points.append(
                        {
                            "id": point_id,
                            "program": "target",
                            "phase": phase,
                            "features": exact_features(batch, query, prefix, phase),
                            "latency_features": latency_features(
                                batch, query, prefix, phase
                            ),
                            "interpolation_axes": point_interpolation_axes,
                            "profiles_required": args.profiles_per_cell,
                            "capture_dispatch_ordinal": math.ceil(prefix / 32) + 1,
                            "direct_shape_arguments": {
                                "batch": batch,
                                "query_tokens": query,
                                "prefix_tokens": prefix,
                                "phase": phase,
                            },
                        }
                    )
    suite = {
        "schema_version": 1,
        "suite_kind": "exact_bqp_batch_shape_profile",
        "profile_domain": "qwen38-bqp-v1-threshold32",
        "model": "qwen3.8-27B",
        "batch_shape_identity": "qwen38-v2",
        "runtime_domain": {
            "tp": 2,
            "dp": 1,
            "ep": 1,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "max_model_len": 512,
            "max_context_tokens": args.max_context_tokens,
            "output_token_reserve": 2,
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 16,
            "long_prefill_token_threshold": 32,
            "kv_block_size": 128,
        },
        "matrix": {
            "batch_exact": batches,
            "query_tokens_exact": queries,
            "prefix_policy": (
                "powers plus lower/upper endpoints of each 128-token KV-block regime"
            ),
            "prefix_anchors_by_query": {
                str(query): prefix_anchors(query, args.max_context_tokens)
                for query in queries
            },
        },
        "interpolation_policy": {
            "numeric_axes": point_interpolation_axes,
            "exact_coordinates": (
                ["effective_batch"]
                if args.interpolate_query_tokens
                else ["effective_batch", "tokens_per_slot"]
            ),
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
                "prefill_chunk_limit",
                "shape_kind",
                *([] if args.interpolate_query_tokens else ["tokens_per_slot"]),
                "kv_block_count",
                "completes_prefill",
                "state_slot_layout",
            ],
            "allow_extrapolation": False,
            "require_complete_cell": True,
            "require_withheld_non_anchor_bracket_error_pct": 5.0,
            "withheld_policy": (
                "query values outside the measured anchor set are validation-only and "
                "are not required for fitting or strict bundle admission"
                if args.interpolate_query_tokens
                else "not_applicable"
            ),
        },
        "profile_load": "direct_tensor_parallel_runner",
        "traffic_coordinates_used_for_latency": False,
        "points": points,
    }
    encoded, digest = _sha256_json(suite)
    output.mkdir(parents=True)
    suite_path = output / "shape-suite.json"
    suite_path.write_bytes(encoded)
    print(
        json.dumps(
            {
                "shape_suite": str(suite_path),
                "shape_suite_sha256": digest,
                "point_count": len(points),
                "profile_workloads_required": len(points) * args.profiles_per_cell,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
