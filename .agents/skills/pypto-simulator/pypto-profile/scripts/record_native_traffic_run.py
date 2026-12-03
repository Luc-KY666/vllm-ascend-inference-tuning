#!/usr/bin/env python3
"""Create a strict native traffic-run record from standalone workload evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_request(record: dict[str, Any], label: str) -> None:
    request = record.get("request")
    response = record.get("response")
    if not isinstance(request, dict) or not isinstance(response, dict):
        raise ValueError(f"{label} is missing request/response objects")
    usage = response.get("usage")
    choices = response.get("choices")
    if not isinstance(usage, dict) or not isinstance(choices, list) or len(choices) != 1:
        raise ValueError(f"{label} is missing exact usage/choice evidence")
    prompt = request.get("prompt")
    output_tokens = request.get("max_tokens")
    if not isinstance(prompt, list) or any(type(token) is not int for token in prompt):
        raise ValueError(f"{label} prompt must be an exact integer-token list")
    if type(output_tokens) is not int or output_tokens < 2:
        raise ValueError(f"{label} output_tokens must be at least two")
    if usage.get("prompt_tokens") != len(prompt):
        raise ValueError(f"{label} prompt usage mismatch")
    if usage.get("completion_tokens") != output_tokens:
        raise ValueError(f"{label} completion usage mismatch")
    if choices[0].get("finish_reason") != "length":
        raise ValueError(f"{label} finish_reason is not length")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--step-timing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    try:
        contract_path = args.contract.resolve()
        workload_path = args.workload.resolve()
        step_timing_path = args.step_timing.resolve()
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        workload = json.loads(workload_path.read_text(encoding="utf-8"))
        if contract.get("schema_version") != 1 or contract.get("kind") != "pypto_workload_contract":
            raise ValueError("contract is not a schema-v1 pypto_workload_contract")
        binding = workload.get("workload_contract")
        if not isinstance(binding, dict):
            raise ValueError("workload has no traffic-contract binding")
        for field in ("workload_contract_sha256", "manifest_sha256"):
            if binding.get(field) != contract.get(field):
                raise ValueError(f"workload {field} does not match the contract")
        lease = workload.get("device_lease")
        if (
            workload.get("evidence_eligible") is not True
            or not isinstance(lease, dict)
            or lease.get("contaminated") is not False
        ):
            raise ValueError("workload device lease is not clean")
        if workload.get("server_returncode") not in (0, -15):
            raise ValueError("workload server cleanup return code is invalid")
        records = [*workload.get("warmup_requests", []), *workload.get("requests", [])]
        if not records:
            raise ValueError("workload has no completed requests")
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(f"request record {index} is invalid")
            _validate_request(record, f"request {index}")
        if not step_timing_path.is_file() or not step_timing_path.read_text(encoding="utf-8").strip():
            raise ValueError("step timing evidence is missing or empty")
        record = {
            "schema_version": 1,
            "kind": "pypto_native_traffic_run",
            "id": args.id,
            "workload_contract_sha256": contract["workload_contract_sha256"],
            "manifest_sha256": contract["manifest_sha256"],
            "lease_clean": True,
            "exact_completion": True,
            "request_count": len(records),
            "physical_devices": lease.get("physical_devices"),
            "workload": {"path": str(workload_path), "sha256": _sha256(workload_path)},
            "step_timing": {
                "path": str(step_timing_path),
                "sha256": _sha256(step_timing_path),
            },
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"error: cannot record native traffic run: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(
        json.dumps(
            {
                "output": str(output),
                "id": args.id,
                "requests": record["request_count"],
                "workload_contract_sha256": record["workload_contract_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
