#!/usr/bin/env python3
"""Materialize one exact traffic-contract round for the standalone HTTP runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--phase", choices=("warmup", "measure"), default="measure")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--requests-output", type=Path, required=True)
    parser.add_argument("--offsets-output", type=Path)
    parser.add_argument("--prompt-token-id", type=int, action="append", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    if args.round < 1:
        parser.error("--round must be positive")
    if any(token < 0 for token in args.prompt_token_id):
        parser.error("--prompt-token-id values must be non-negative")
    requests_output = args.requests_output.resolve()
    offsets_output = args.offsets_output.resolve() if args.offsets_output is not None else None
    if requests_output.exists() or (offsets_output is not None and offsets_output.exists()):
        print("error: refusing existing requests or offsets output", file=sys.stderr)
        return 2
    try:
        contract = json.loads(args.contract.resolve().read_text(encoding="utf-8"))
        if contract.get("schema_version") != 1 or contract.get("kind") != "pypto_workload_contract":
            raise ValueError("contract must be a schema-v1 pypto_workload_contract")
        case = next(item for item in contract["cases"] if item["id"] == args.case)
        round_record = next(
            item
            for item in case["rounds"]
            if item["phase"] == args.phase and item["round"] == args.round
        )
        offsets = round_record["arrival_offsets_ms"]
        if offsets is None and offsets_output is not None:
            raise ValueError(
                "completion-driven wave traffic has no fixed offsets; omit --offsets-output"
            )
        if offsets is not None and offsets_output is None:
            raise ValueError("scheduled traffic requires --offsets-output")
        if offsets is not None and len(offsets) != len(case["request_shapes"]):
            raise ValueError("contract round offsets do not match request shapes")
    except (OSError, ValueError, KeyError, StopIteration, json.JSONDecodeError) as error:
        print(f"error: cannot materialize traffic contract: {error}", file=sys.stderr)
        return 2
    requests = []
    for shape in case["request_shapes"]:
        input_tokens = int(shape["input_tokens"])
        prompt = [
            args.prompt_token_id[index % len(args.prompt_token_id)]
            for index in range(input_tokens)
        ]
        requests.append(
            {
                "model": args.model,
                "prompt": prompt,
                "max_tokens": int(shape["output_tokens"]),
                "temperature": 0,
                "top_p": 1,
                "ignore_eos": True,
                "return_token_ids": True,
                "stream": False,
            }
        )
    document = {
        "schema_version": 1,
        "kind": "pypto_standalone_traffic_requests",
        "workload_contract_sha256": contract["workload_contract_sha256"],
        "manifest_sha256": contract["manifest_sha256"],
        "case": args.case,
        "phase": args.phase,
        "round": args.round,
        "requests": requests,
    }
    requests_output.parent.mkdir(parents=True, exist_ok=True)
    if offsets_output is not None:
        offsets_output.parent.mkdir(parents=True, exist_ok=True)
    requests_output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    if offsets_output is not None:
        offsets_output.write_text(
            json.dumps(offsets, indent=2) + "\n", encoding="ascii"
        )
    print(
        json.dumps(
            {
                "requests_output": str(requests_output),
                "offsets_output": str(offsets_output) if offsets_output is not None else None,
                "requests": len(requests),
                "case": args.case,
                "phase": args.phase,
                "round": args.round,
                "workload_contract_sha256": contract["workload_contract_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
