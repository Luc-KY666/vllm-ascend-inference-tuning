#!/usr/bin/env python3
"""Run one exact Qwen3.8 BxQxP batch shape directly through the TP2 runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def precondition_chunks(
    prefix_tokens: int,
    limit: int = 32,
    *,
    initial_checkpoint: int = 32,
) -> list[dict[str, int]]:
    if prefix_tokens < 0 or limit < 1 or initial_checkpoint < 1:
        raise ValueError(
            "prefix tokens must be non-negative and chunk limits must be positive"
        )
    chunks = []
    position = 0
    while position < prefix_tokens:
        active_limit = initial_checkpoint if position == 0 else limit
        count = min(active_limit, prefix_tokens - position)
        chunks.append({"position": position, "tokens": count})
        position += count
    return chunks


def target_dispatch_ordinal(
    prefix_tokens: int,
    limit: int = 32,
    *,
    initial_checkpoint: int = 32,
) -> int:
    return len(
        precondition_chunks(
            prefix_tokens,
            limit,
            initial_checkpoint=initial_checkpoint,
        )
    ) + 1


def _slot_record(slot: Any) -> dict[str, Any]:
    return {
        "request_id": slot.request.request_id,
        "phase": slot.phase,
        "position": slot.position,
        "tokens": len(slot.token_ids),
        "completes_prefill": slot.completes_prefill,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--query-tokens", type=int, required=True)
    parser.add_argument("--prefix-tokens", type=int, required=True)
    parser.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--prompt-token-id", type=int, default=85)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--long-prefill-token-threshold", type=int, default=32)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"refusing existing output: {args.output}")
    if args.batch not in {1, 2, 4, 8, 16}:
        parser.error("batch must be one of 1,2,4,8,16")
    if args.query_tokens < 1:
        parser.error("query tokens must be positive")
    if args.phase == "decode" and args.query_tokens != 1:
        parser.error("decode profile requires query-tokens=1")
    if args.phase == "decode" and args.prefix_tokens < 1:
        parser.error("decode profile requires a positive KV prefix")
    if args.long_prefill_token_threshold < 0:
        parser.error("long-prefill-token-threshold must be non-negative")
    if args.batch * args.query_tokens > args.max_num_batched_tokens:
        parser.error("batch query tokens exceed the global token budget")
    if args.prefix_tokens + args.query_tokens + 2 > args.max_model_len:
        parser.error("prefix + query + output reserve exceed max-model-len")
    if args.max_num_seqs < args.batch:
        parser.error("max-num-seqs is smaller than the batch")

    dispatch_limit = args.long_prefill_token_threshold or (
        args.max_num_batched_tokens // args.batch
    )
    if dispatch_limit < 1:
        parser.error("global token budget is too small for the batch")
    if args.query_tokens > dispatch_limit:
        parser.error("query tokens exceed the effective scheduler chunk limit")

    # Imports stay below argument validation so unit tests and --help do not initialize NPU packages.
    from serving.distributed import SamplingParams, ServingConfig
    from serving.runtime import TensorParallelRunner
    from serving.schedule import BatchSlot, RequestState

    config = ServingConfig(
        model_root=args.model_root.resolve(),
        devices=(0, 1),
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        speculative_tokens=0,
        prefix_cache=False,
        served_model_name="qwen3.8-27B",
        long_prefill_token_threshold=args.long_prefill_token_threshold,
    )
    runner = TensorParallelRunner(config)
    requests = []
    target_slots = []
    precondition_records = []
    result: list[list[int] | None] | None = None
    try:
        runner.start()
        total_prompt = args.prefix_tokens + (args.query_tokens if args.phase == "prefill" else 0)
        for _ in range(args.batch):
            request = RequestState(
                prompt_ids=[args.prompt_token_id] * total_prompt,
                max_tokens=2,
                stop_token_ids=frozenset(),
                sampling=SamplingParams(temperature=0.0, top_p=1.0),
            )
            if runner.admit(request) != 0:
                raise RuntimeError("direct shape profile unexpectedly restored a cached prefix")
            requests.append(request)

        chunks = precondition_chunks(args.prefix_tokens, dispatch_limit)
        for chunk_index, chunk in enumerate(chunks):
            completes = args.phase == "decode" and chunk_index == len(chunks) - 1
            slots = [
                BatchSlot(
                    request=request,
                    token_ids=tuple(
                        request.prompt_ids[
                            chunk["position"] : chunk["position"] + chunk["tokens"]
                        ]
                    ),
                    position=chunk["position"],
                    phase="prefill",
                    completes_prefill=completes,
                )
                for request in requests
            ]
            outputs = runner.run_batch(slots)
            precondition_records.append(
                {
                    "dispatch_ordinal": chunk_index + 1,
                    "slots": [_slot_record(slot) for slot in slots],
                }
            )
            if completes:
                if any(not isinstance(tokens, list) or len(tokens) != 1 for tokens in outputs):
                    raise RuntimeError("decode preconditioning did not emit one token per request")
                for request, tokens in zip(requests, outputs, strict=True):
                    request.generated.extend(tokens)
            elif any(tokens is not None for tokens in outputs):
                raise RuntimeError("intermediate preconditioning unexpectedly emitted tokens")

        if args.phase == "prefill":
            target_slots = [
                BatchSlot(
                    request=request,
                    token_ids=tuple(
                        request.prompt_ids[
                            args.prefix_tokens : args.prefix_tokens + args.query_tokens
                        ]
                    ),
                    position=args.prefix_tokens,
                    phase="prefill",
                    completes_prefill=True,
                )
                for request in requests
            ]
        else:
            target_slots = [
                BatchSlot(
                    request=request,
                    token_ids=(request.generated[-1],),
                    position=args.prefix_tokens,
                    phase="decode",
                    completes_prefill=False,
                )
                for request in requests
            ]
        result = runner.run_batch(target_slots)
        if any(not isinstance(tokens, list) or not tokens for tokens in result):
            raise RuntimeError("target shape dispatch did not emit token IDs")
        summary = {
            "schema_version": 1,
            "status": "complete",
            "profile_domain": "qwen38-bqp-v2-long-chunk",
            "configuration": {
                "tp": 2,
                "dp": 1,
                "ep": 1,
                "mtp_tokens": 0,
                "prefix_cache": False,
                "max_model_len": args.max_model_len,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "max_num_seqs": args.max_num_seqs,
                "long_prefill_token_threshold": args.long_prefill_token_threshold,
                "effective_post_checkpoint_chunk_limit": dispatch_limit,
            },
            "shape": {
                "batch": args.batch,
                "query_tokens": args.query_tokens,
                "prefix_tokens": args.prefix_tokens,
                "phase": args.phase,
            },
            "precondition_dispatches": precondition_records,
            "target_dispatch_ordinal": target_dispatch_ordinal(
                args.prefix_tokens, dispatch_limit
            ),
            "target_slots": [_slot_record(slot) for slot in target_slots],
            "target_outputs": result,
            "target_invocation": runner.invocations[-1],
            "memory": runner.memory_stats,
            "memory_admission": runner.admission,
            "resource_policy": runner.resource_policy,
            "traffic_coordinates_used": False,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="ascii"
        )
    finally:
        for request in requests:
            try:
                runner.release(request)
            except BaseException:
                pass
        runner.close()
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
