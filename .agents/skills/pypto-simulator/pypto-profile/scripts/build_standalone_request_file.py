#!/usr/bin/env python3
"""Build deterministic exact-token standalone completion request files."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path


def _length_domain(value: str) -> tuple[int, int]:
    fields = value.split(":", 1)
    try:
        low = int(fields[0])
        high = int(fields[-1])
    except ValueError as error:
        raise argparse.ArgumentTypeError("length must be N or MIN:MAX") from error
    if low < 1 or high < low:
        raise argparse.ArgumentTypeError("length bounds must be positive and ordered")
    return low, high


def build_requests(
    count: int,
    input_domain: tuple[int, int],
    output_domain: tuple[int, int],
    prompt_token_ids: list[int],
    model: str,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, int]]]:
    rng = random.Random(seed)
    requests: list[dict[str, object]] = []
    shapes: list[dict[str, int]] = []
    for index in range(count):
        input_tokens = rng.randint(*input_domain)
        output_tokens = rng.randint(*output_domain)
        prompt = [prompt_token_ids[offset % len(prompt_token_ids)] for offset in range(input_tokens)]
        requests.append(
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": output_tokens,
                "temperature": 0,
                "top_p": 1,
                "ignore_eos": True,
                "return_token_ids": True,
                "stream": False,
            }
        )
        shapes.append(
            {
                "request_index": index + 1,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )
    return requests, shapes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--input-tokens", type=_length_domain, required=True, metavar="N|MIN:MAX")
    parser.add_argument("--output-tokens", type=_length_domain, required=True, metavar="N|MIN:MAX")
    parser.add_argument("--prompt-token-id", type=int, action="append", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if any(token < 0 for token in args.prompt_token_id):
        parser.error("--prompt-token-id values must be non-negative")
    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    requests, shapes = build_requests(
        args.requests,
        args.input_tokens,
        args.output_tokens,
        args.prompt_token_id,
        args.model,
        args.seed,
    )
    document = {
        "schema_version": 1,
        "generator": {
            "seed": args.seed,
            "input_tokens": {"min": args.input_tokens[0], "max": args.input_tokens[1]},
            "output_tokens": {"min": args.output_tokens[0], "max": args.output_tokens[1]},
            "prompt_token_ids": args.prompt_token_id,
            "model": args.model,
        },
        "shapes": shapes,
        "requests": requests,
    }
    encoded = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("ascii")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded)
    print(
        json.dumps(
            {
                "output": str(output),
                "requests": len(requests),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
