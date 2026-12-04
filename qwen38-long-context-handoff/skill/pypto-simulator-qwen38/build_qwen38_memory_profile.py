#!/usr/bin/env python3
"""Build an exact Qwen3.8 standalone memory profile from native workload metrics."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def _option(command: list[str], name: str) -> str:
    try:
        index = command.index(name)
    except ValueError as error:
        raise ValueError(f"native command lacks {name}") from error
    if index + 1 >= len(command):
        raise ValueError(f"native command has no value for {name}")
    return command[index + 1]


def build_profile(base: dict[str, Any], workload: dict[str, Any], source: Path, workload_id: str) -> dict[str, Any]:
    if workload.get("evidence_eligible") is not True:
        raise ValueError("native workload is not evidence eligible")
    lease = workload.get("device_lease")
    if not isinstance(lease, dict) or lease.get("contaminated") or lease.get("lease_changed"):
        raise ValueError("native workload has a contaminated device lease")
    if lease.get("errors"):
        raise ValueError("native workload device monitor has errors")
    command = workload.get("command")
    if not isinstance(command, list):
        raise ValueError("native workload has no command array")
    devices = [int(value) for value in _option(command, "--devices").split(",")]
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("memory profile requires two unique physical devices")
    tp, dp, ep = (int(_option(command, name)) for name in ("--tp", "--dp", "--ep"))
    if (tp, dp, ep) != (2, 1, 1):
        raise ValueError("memory profile requires TP2/DP1/EP1")
    max_model_len = int(_option(command, "--max-model-len"))
    max_batched = int(_option(command, "--max-num-batched-tokens"))
    max_seqs = int(_option(command, "--max-num-seqs"))
    mtp_tokens = int(_option(command, "--num-speculative-tokens"))
    prefix_cache = bool(int(_option(command, "--prefix-cache")))
    request_execution = workload.get("request_execution")
    if not isinstance(request_execution, dict):
        raise ValueError("native workload has no request execution contract")
    request_concurrency = request_execution.get("requested_concurrency")
    if type(request_concurrency) is not int or not 1 <= request_concurrency <= max_seqs:
        raise ValueError("native workload has invalid request concurrency")
    arrival_mode = request_execution.get("arrival_mode")
    if arrival_mode != "waves":
        raise ValueError("memory profile currently requires deterministic request waves")

    metrics = workload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("native workload has no metrics")
    execution = metrics.get("model_execution")
    if not isinstance(execution, dict):
        raise ValueError("native workload has no model_execution metrics")
    memory = execution.get("memory")
    admission = execution.get("memory_admission")
    policy = execution.get("resource_policy")
    if not isinstance(memory, list) or not isinstance(admission, list) or not isinstance(policy, dict):
        raise ValueError("native workload has incomplete memory/resource metrics")
    if {int(row["rank"]) for row in memory} != {0, 1}:
        raise ValueError("native memory metrics do not cover logical ranks 0 and 1")
    if {int(row["rank"]) for row in admission} != {0, 1}:
        raise ValueError("native admission metrics do not cover logical ranks 0 and 1")

    result = copy.deepcopy(base)
    result["producer"] = "pypto-simulator/qwen38-domain-memory-v3"
    result["strict_ready"] = True
    result["support_domain"].update(
        {
            "tp": tp,
            "dp": dp,
            "ep": ep,
            "mtp_tokens": mtp_tokens,
            "prefix_cache": prefix_cache,
            "max_model_len": max_model_len,
            "max_num_batched_tokens": max_batched,
            "max_num_seqs": max_seqs,
            "request_concurrency": request_concurrency,
            "traffic": "synchronized_waves",
            "content_policy": "metadata_only_exact_virtual_address_reservation",
        }
    )
    domains = result["allocation_domains"]
    domains["pool_blocks"] = int(execution["pool_blocks"])
    domains["block_size"] = int(execution["block_size"])
    domains["runtime_policy_bytes_per_rank"] = {
        "ring_heaps": [int(value) for value in policy["ring_heap_bytes"]],
        "communication_live": int(policy["communication_live_bytes"]),
        "dynamic_scratch": int(policy["scratch_bytes"]),
        "host_argument_staging": int(policy["host_argument_staging_bytes"]),
        "reset_staging_reserve": int(policy["reset_staging_reserve_bytes"]),
        "native_future_margin": int(policy["native_future_margin_bytes"]),
        "future_bytes_after_prepare": int(policy["future_bytes_after_prepare"]),
    }

    logical_per_rank = int(
        domains["logical_extent_bytes_per_rank"]["weight_banks"]
        + domains["logical_extent_bytes_per_rank"]["resident_state_and_kv_total"]
    )
    totals = {int(row["hbm_total_bytes"]) for row in memory}
    committed = {int(row["committed_bytes"]) for row in memory}
    if len(totals) != 1 or len(committed) != 1:
        raise ValueError("rank memory totals/committed bytes are not identical")
    total_bytes = next(iter(totals))
    committed_bytes = next(iter(committed))
    used_by_rank = {int(row["rank"]): int(row["hbm_used_bytes"]) for row in memory}
    runtime_reserved = max(used_by_rank[rank] - committed_bytes for rank in (0, 1))
    driver_visible = max(used_by_rank[rank] - logical_per_rank for rank in (0, 1))
    free_bytes = min(total_bytes - used_by_rank[rank] for rank in (0, 1))
    if min(runtime_reserved, driver_visible, free_bytes) < 0:
        raise ValueError("native memory accounting produced a negative byte count")

    footprint = result["footprint_model"]
    footprint.update(
        {
            "estimator": "exact_native_workload_and_code_abi",
            "native_total_bytes": total_bytes,
            "native_free_bytes": free_bytes,
            "native_simpler_committed_bytes": committed_bytes,
            "driver_visible_non_kv_bytes": driver_visible,
            "reserved_bytes": runtime_reserved,
            "min_reserved_bytes": runtime_reserved,
            "max_reserved_bytes": runtime_reserved,
            "workload_count": 1,
            "workload_ids": [workload_id],
            "strict_ready": True,
            "non_strict_reason": None,
        }
    )
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    result["memory_evidence"] = [
        {
            "workload_id": workload_id,
            "source_workload": str(source.resolve()),
            "source_workload_sha256": source_sha,
            "physical_devices": devices,
            "logical_ranks": [0, 1],
            "rank_metrics": memory,
            "memory_admission": admission,
            "total_bytes": total_bytes,
            "free_bytes": free_bytes,
            "simpler_committed_bytes": committed_bytes,
            "driver_visible_non_kv_bytes": driver_visible,
            "runtime_reserved_bytes": runtime_reserved,
            "weight_state_bytes_per_rank": logical_per_rank,
            "rank_coverage": [0, 1],
        }
    ]
    for model in result.get("models", []):
        model["workload_count"] = 1
        model["workload_ids"] = [workload_id]
        for point in model.get("points", []):
            point["workload_count"] = 1
            point["workload_ids"] = [workload_id]
    for sample in result.get("samples", []):
        sample["workload_id"] = workload_id
    result["native_runtime_policy"] = policy
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-profile", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--workload-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing existing output: {args.output}")
    base = json.loads(args.base_profile.read_text(encoding="utf-8"))
    workload = json.loads(args.workload.read_text(encoding="utf-8"))
    result = build_profile(base, workload, args.workload, args.workload_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps({"output": str(args.output.resolve()), "strict_ready": result["strict_ready"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
