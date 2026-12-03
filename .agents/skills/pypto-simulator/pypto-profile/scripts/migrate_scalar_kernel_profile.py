#!/usr/bin/env python3
"""Migrate legacy kernel profiles to scalar kernel-name/input-shape cells."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from pypto_contract import (
    ContractError,
    canonical_json,
    kernel_shape_signature,
    read_json,
    write_json,
)

SLOTS = ("AIC", "AIV0", "AIV1")
NEW_CONTRACT = "duration_by_kernel_name_and_ordered_input_shapes"
LEGACY_CONTRACT = "duration_by_kernel_implementation_and_ordered_argument_shapes"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-manifest", type=Path, required=True)
    parser.add_argument("--kernel-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude-kernel-name",
        action="append",
        default=[],
        help="exclude an explicitly audited control primitive; repeat as needed",
    )
    parser.add_argument(
        "--duration-sample-source",
        choices=("anonymous_blocks", "launch_max"),
        default="anonymous_blocks",
        help="choose anonymous per-block work samples or measured launch critical maxima",
    )
    return parser.parse_args()


def _legacy_signature(kernel_name: str, task: dict[str, Any]) -> dict[str, Any]:
    args = task.get("metadata", {}).get("args", [])
    if not isinstance(args, list):
        raise ContractError("task metadata.args must be a list")
    ordered: list[tuple[int, list[int]]] = []
    for index, raw in enumerate(args):
        if not isinstance(raw, dict):
            raise ContractError(f"task metadata.args[{index}] must be an object")
        ordered.append(
            (
                int(raw.get("idx", index)),
                [int(value) for value in raw.get("shape", [])],
            )
        )
    return {
        "kernel_name": kernel_name,
        "ordered_argument_shapes": [shape for _, shape in sorted(ordered)],
    }


def _key(signature: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(signature).encode("utf-8")).hexdigest()[:24]


def migrate(
    profile: dict[str, Any],
    legacy: dict[str, Any],
    excluded_names: set[str],
    sample_source: str = "anonymous_blocks",
) -> dict[str, Any]:
    if sample_source not in {"anonymous_blocks", "launch_max"}:
        raise ContractError(f"unsupported duration sample source: {sample_source}")
    if not isinstance(profile.get("tasks"), list):
        raise ContractError("profile manifest has no tasks array")
    if (
        legacy.get("schema_version") != 1
        or legacy.get("kind") != "pypto_kernel_profile"
        or legacy.get("performance_contract") != LEGACY_CONTRACT
        or not isinstance(legacy.get("kernel_samples"), list)
    ):
        raise ContractError("kernel profile is not a supported legacy profile")

    mappings: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for task in profile["tasks"]:
        names = task.get("kernel_names_by_subslot", {})
        for slot, func_id in zip(SLOTS, task.get("kernel_ids", [-1, -1, -1])):
            if int(func_id) < 0:
                continue
            kernel_name = str(names.get(slot, "")).strip()
            if not kernel_name:
                raise ContractError(f"task {task.get('task_id')} has no kernel name for {slot}")
            legacy_key = _key(_legacy_signature(kernel_name, task))
            signature = kernel_shape_signature(kernel_name, task)
            mappings[legacy_key][canonical_json(signature)] = signature

    groups: dict[str, dict[str, Any]] = {}
    excluded_samples = 0
    for index, item in enumerate(legacy["kernel_samples"]):
        if not isinstance(item, dict):
            raise ContractError(f"kernel_samples[{index}] must be an object")
        signature = item.get("signature", {})
        kernel_name = str(signature.get("kernel_name", ""))
        if kernel_name in excluded_names:
            excluded_samples += 1
            continue
        old_key = str(item.get("kernel_shape_key", ""))
        candidates = list(mappings.get(old_key, {}).values())
        if len(candidates) != 1:
            raise ContractError(
                f"legacy kernel cell {old_key} maps to {len(candidates)} input-shape signatures"
            )
        new_signature = candidates[0]
        new_key = _key(new_signature)
        group = groups.setdefault(
            new_key,
            {
                "kernel_shape_key": new_key,
                "signature": new_signature,
                "duration_samples_us": [],
                "observed_func_ids": set(),
                "observed_subslots": set(),
                "observed_block_nums": set(),
                "invocation_count": 0,
                "example_task_ids": [],
            },
        )
        if group["signature"] != new_signature:
            raise ContractError(f"kernel input-shape key collision for {new_key}")
        anonymous_blocks = [
            float(value)
            for epoch in item.get("block_duration_samples_us", [])
            for value in epoch
        ]
        launch_maxima = [float(value) for value in item.get("duration_samples_us", [])]
        if sample_source == "launch_max":
            values = launch_maxima
        else:
            values = anonymous_blocks or launch_maxima
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ContractError(f"invalid scalar duration sample for {old_key}")
        group["duration_samples_us"].extend(values)
        group["observed_func_ids"].update(int(value) for value in item.get("observed_func_ids", []))
        group["observed_subslots"].update(str(value) for value in item.get("observed_subslots", []))
        group["observed_block_nums"].update(int(value) for value in item.get("observed_block_nums", []))
        group["invocation_count"] += int(item.get("invocation_count", 0))
        for task_id in item.get("example_task_ids", []):
            value = str(task_id)
            if value not in group["example_task_ids"] and len(group["example_task_ids"]) < 8:
                group["example_task_ids"].append(value)

    samples = []
    for key in sorted(groups):
        group = groups[key]
        samples.append(
            {
                **{name: value for name, value in group.items() if not isinstance(value, set)},
                "observed_func_ids": sorted(group["observed_func_ids"]),
                "observed_subslots": sorted(group["observed_subslots"]),
                "observed_block_nums": sorted(group["observed_block_nums"]),
                "workload_id": legacy.get("source", {}).get("workload_id"),
            }
        )
    return {
        "schema_version": 1,
        "kind": "pypto_kernel_profile",
        "performance_contract": NEW_CONTRACT,
        "source": legacy.get("source", {}),
        "migration": {
            "producer": "migrate_scalar_kernel_profile",
            "legacy_performance_contract": LEGACY_CONTRACT,
            "duration_sample_source": sample_source,
            "block_indexed_samples_discarded": True,
            "anonymous_block_duration_samples_reused": sample_source == "anonymous_blocks",
            "launch_max_samples_reused": sample_source == "launch_max",
            "launch_max_samples_used_only_when_block_samples_absent": (
                sample_source == "anonymous_blocks"
            ),
            "excluded_kernel_names": sorted(excluded_names),
            "excluded_kernel_sample_count": excluded_samples,
        },
        "kernel_samples": samples,
    }



def main() -> int:
    args = parse_args()
    try:
        migrated = migrate(
            read_json(args.profile_manifest),
            read_json(args.kernel_profile),
            {str(value) for value in args.exclude_kernel_name},
            args.duration_sample_source,
        )
        write_json(args.output, migrated)
    except (OSError, TypeError, ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
