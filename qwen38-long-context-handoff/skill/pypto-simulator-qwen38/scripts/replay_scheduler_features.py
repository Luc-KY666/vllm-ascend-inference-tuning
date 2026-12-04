#!/usr/bin/env python3
"""Replay Qwen3.8 scheduler shapes without initializing an NPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class ReplayRunner:
    def __init__(
        self,
        max_model_len: int,
        token_budget: int,
        max_seqs: int,
        chunk_threshold: int,
    ) -> None:
        self.settings = SimpleNamespace(
            speculative_tokens=0,
            prefix_cache=False,
            max_model_len=max_model_len,
            max_num_batched_tokens=token_budget,
        )
        self.chunk_threshold = chunk_threshold
        self.max_seqs = max_seqs
        self.requests: dict[str, dict[str, int]] = {}

    @staticmethod
    def _bucket(count: int) -> int:
        return next(value for value in (1, 4, 16, 32) if count <= value)

    def _row_buckets(self, batch: int) -> range:
        limit = min(
            self.settings.max_num_batched_tokens,
            batch * max(self.chunk_threshold, 1),
        )
        ceiling = max(16, (limit + 15) // 16 * 16)
        return range(16, ceiling + 1, 16)

    def admit(self, request: Any) -> int:
        occupied = {record["slot"] for record in self.requests.values()}
        slot = next(value for value in range(self.max_seqs) if value not in occupied)
        self.requests[request.request_id] = {"slot": slot}
        return 0

    def release(self, request: Any) -> None:
        self.requests.pop(request.request_id, None)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument(
        "--serving-root",
        type=Path,
        required=True,
        help="Qwen3.8 standalone serving package containing serving/",
    )
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--max-seqs", type=int, default=16)
    parser.add_argument("--long-prefill-token-threshold", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing existing output: {args.output}")
    if args.concurrency < 2 or args.concurrency > args.max_seqs:
        parser.error("concurrency must be in [2,max-seqs]")

    os.environ.setdefault("PYPTO_QWEN38_BATCH_SHAPE_IDENTITY", "v2")
    if not (args.serving_root / "serving" / "schedule.py").is_file():
        parser.error("serving-root does not contain serving/schedule.py")
    sys.path.insert(0, str(args.serving_root.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serving.distributed import SamplingParams
    from serving.schedule import RequestState, Scheduler
    import qwen38_standalone_adapter as adapter

    payload = json.loads(args.requests.read_text(encoding="utf-8"))
    rows = payload.get("requests")
    if not isinstance(rows, list) or not rows:
        parser.error("request file has no requests")
    requests = []
    for index, row in enumerate(rows):
        prompt = row.get("prompt")
        max_tokens = row.get("max_tokens")
        if not isinstance(prompt, list) or not prompt or not isinstance(max_tokens, int):
            parser.error(f"invalid request row {index}")
        requests.append(
            RequestState(
                prompt_ids=[int(value) for value in prompt],
                max_tokens=max_tokens,
                stop_token_ids=frozenset(),
                request_id=f"replay-{index + 1:03d}",
                sampling=SamplingParams(temperature=0.0, top_p=1.0),
            )
        )

    runner = ReplayRunner(
        args.max_model_len,
        args.token_budget,
        args.max_seqs,
        args.long_prefill_token_threshold,
    )
    scheduler = Scheduler(
        runner,
        frozenset(),
        max_active=args.max_seqs,
        max_model_len=args.max_model_len,
        token_budget=args.token_budget,
        long_prefill_token_threshold=args.long_prefill_token_threshold,
        speculative_tokens=0,
    )
    waiting = list(requests)
    active: list[Any] = []

    def fill() -> None:
        while waiting and len(active) < args.concurrency:
            request = waiting.pop(0)
            request.prefill_offset = runner.admit(request)
            active.append(request)

    fill()
    steps = []
    feature_counts: dict[str, int] = {}
    while active:
        slots = scheduler._batch_slots(active)
        features = adapter._model_features(
            runner,
            "target",
            slots,
            [slot.token_ids for slot in slots],
            [slot.position for slot in slots],
        )
        dispatch_features = adapter.project_runtime_features(features)
        key = _canonical(dispatch_features)
        feature_counts[key] = feature_counts.get(key, 0) + 1
        steps.append(
            {
                "step": len(steps) + 1,
                "features": dispatch_features,
                "exact_runtime_features": features,
                "slots": [
                    {
                        "request_id": slot.request.request_id,
                        "phase": slot.phase,
                        "position": slot.position,
                        "tokens": len(slot.token_ids),
                        "completes_prefill": slot.completes_prefill,
                    }
                    for slot in slots
                ],
            }
        )
        finished = []
        for slot in slots:
            request = slot.request
            if slot.phase == "prefill":
                request.prefill_offset += len(slot.token_ids)
            if slot.phase == "prefill" and not slot.completes_prefill:
                continue
            request.generated.append(85)
            if len(request.generated) >= request.max_tokens:
                finished.append(request)
                runner.release(request)
        if finished:
            finished_ids = {request.request_id for request in finished}
            active = [request for request in active if request.request_id not in finished_ids]
        fill()

    unique_features = [
        {"features": json.loads(key), "invocation_count": count}
        for key, count in sorted(feature_counts.items())
    ]
    result = {
        "schema_version": 1,
        "kind": "qwen38_scheduler_shape_replay",
        "status": "diagnostic_only",
        "native_evidence": False,
        "warning": (
            "CPU replay predicts scheduler slots only; it is not kernel duration, "
            "clean-lease, control capture, or acceptance evidence."
        ),
        "configuration": {
            "concurrency": args.concurrency,
            "max_model_len": args.max_model_len,
            "token_budget": args.token_budget,
            "max_seqs": args.max_seqs,
            "long_prefill_token_threshold": args.long_prefill_token_threshold,
        },
        "request_count": len(requests),
        "step_count": len(steps),
        "unique_feature_count": len(unique_features),
        "unique_features": unique_features,
        "steps": steps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
