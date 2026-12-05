#!/usr/bin/env python3
"""Export a PyPTO profile manifest from native deps and chip-swimlane artifacts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from model_adapter import load_bridge_module
from pypto_contract import (
    ContractError,
    kernel_shape_key,
    kernel_shape_signature,
    normalize_profile_manifest,
    write_json,
)

SLOTS = ("AIC", "AIV0", "AIV1")
COMM_RE = re.compile(
    r"(?:allreduce|allgather|reduce_scatter|alltoall|send|recv|window|hccs|comm|"
    r"tp_(?:reuse|publish|ready|wait|reduce|release|clear_credits)|"
    r"remote_(?:load|store)|notify|(?:^|_)wait(?:$|_))",
    re.IGNORECASE,
)
SAMPLE_RE = re.compile(r"(?:greedy|sample)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--deps", type=Path)
    parser.add_argument("--swimlane", type=Path)
    parser.add_argument("--name-map", type=Path)
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--program")
    parser.add_argument("--workload-id", help="stable identity for one independent native capture")
    parser.add_argument("--features-json", default="{}", help="exact runtime feature object or path")
    parser.add_argument(
        "--latency-features-json",
        help=(
            "adapter-validated latency-coordinate projection object or path; "
            "the exact runtime features remain bound in source evidence"
        ),
    )
    parser.add_argument(
        "--control-evidence-json",
        help="adapter-owned request-level control evidence object or path",
    )
    parser.add_argument("--require-level4", action="store_true")
    parser.add_argument(
        "--separate-kernel-profile",
        action="store_true",
        help=(
            "write task/DAG metadata without duration samples; all performance "
            "evidence remains exclusively in kernel_profile.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _one(path: Path, pattern: str, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    matches = sorted(path.glob(pattern))
    if len(matches) != 1:
        raise ContractError(f"expected one {pattern!r} under {path}, found {len(matches)}")
    return matches[0].resolve()


def _json_object(raw: str, option: str) -> dict[str, Any]:
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        text = raw
    else:
        candidate = Path(raw)
        text = candidate.read_text(encoding="utf-8") if candidate.is_file() else raw
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ContractError(f"{option} must decode to an object")
    return value


def _features(raw: str) -> dict[str, Any]:
    value = _json_object(raw, "--features-json")
    nested = value.get("features")
    if isinstance(nested, dict) and value.get("dispatch_ordinal") is not None:
        return nested
    return value


def _kernel_latency_context(
    adapter: Any | None, kernel_name: str, features: dict[str, Any]
) -> dict[str, Any] | None:
    if adapter is None:
        return None
    context_builder = getattr(adapter, "kernel_latency_context", None)
    if not callable(context_builder):
        return None
    context = context_builder(kernel_name, features)
    if context is None:
        return None
    if not isinstance(context, dict) or not context:
        raise ContractError("kernel_latency_context must return a non-empty object or None")
    try:
        normalized = json.loads(json.dumps(context, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ContractError("kernel latency context must be finite JSON data") from error
    if not isinstance(normalized, dict) or normalized != context:
        raise ContractError("kernel latency context is not canonically JSON-serializable")
    return normalized


def _load_converter():
    try:
        from simpler_setup.tools import swimlane_converter
    except ImportError as error:
        raise ContractError("simpler_setup is required to decode chip-swimlane artifacts") from error
    return swimlane_converter


def _name_map(path: Path) -> dict[int, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("callable_id_to_name", data)
    if not isinstance(raw, dict):
        raise ContractError(f"invalid name map: {path}")
    return {int(key): str(value) for key, value in raw.items()}


def _program_name(capture_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    sidecar = capture_dir / "dispatch_program.json"
    if sidecar.is_file():
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        for key in ("program", "program_name", "name", "dispatch_program"):
            if data.get(key):
                return str(data[key])
    return capture_dir.name or "default"


def _workload_identity(capture_dir: Path, explicit: str | None) -> tuple[str, dict[str, Any]]:
    if explicit:
        value = explicit.strip()
        if not value:
            raise ContractError("--workload-id cannot be empty")
        return value, {"workload_id_source": "explicit"}

    timing_path = capture_dir / "dispatch_identity.timing.json"
    if not timing_path.is_file():
        raise ContractError("native capture requires --workload-id or dispatch_identity.timing.json")
    data = json.loads(timing_path.read_text(encoding="utf-8"))
    required = ("owner_instance_id", "run_id", "endpoint_dispatch_id", "callable_digest")
    if any(data.get(field) in (None, "") for field in required):
        raise ContractError(f"incomplete timing dispatch identity: {timing_path}")
    identity = {
        "owner_instance_id": str(data["owner_instance_id"]),
        "run_id": int(data["run_id"]),
        "endpoint_dispatch_id": int(data["endpoint_dispatch_id"]),
        "callable_digest": str(data["callable_digest"]),
    }
    workload_id = (
        f"{identity['owner_instance_id']}:{identity['run_id']}:"
        f"{identity['endpoint_dispatch_id']}:{identity['callable_digest'][:16]}"
    )
    return workload_id, {"workload_id_source": str(timing_path.resolve()), **identity}


def _capture_rank(capture_dir: Path) -> int | None:
    observed: set[int] = set()
    for identity_name in ("dispatch_identity.timing.json", "dispatch_identity.json"):
        identity_path = capture_dir / identity_name
        if not identity_path.is_file():
            continue
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if identity.get("chip_rank") is not None:
            observed.add(int(identity["chip_rank"]))
    for parent in (capture_dir, *capture_dir.parents):
        match = re.fullmatch(r"rank([0-9]+)", parent.name)
        if match is not None:
            observed.add(int(match.group(1)))
            break
    if len(observed) > 1:
        raise ContractError(f"capture rank identity mismatch: {sorted(observed)}")
    return next(iter(observed)) if observed else None


def _task_id(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ContractError(f"invalid task id {value!r}") from error


def _physical_slot_map(swimlane_path: Path, decoded: dict[str, Any]) -> dict[int, str]:
    if decoded.get("runtime") != "tensormap_and_ringbuffer":
        return {}

    data = json.loads(swimlane_path.read_text(encoding="utf-8"))
    metadata = data.get("metadata", {})
    core_types = metadata.get("core_types")
    if not isinstance(core_types, list) or not core_types or len(core_types) % 3:
        raise ContractError("invalid tensormap_and_ringbuffer core topology metadata")
    aic_count = len(core_types) // 3
    expected = ["aic"] * aic_count + ["aiv"] * (2 * aic_count)
    if core_types != expected:
        raise ContractError("unsupported tensormap_and_ringbuffer core topology")

    slots = {core_id: "AIC" for core_id in range(aic_count)}
    for core_id in range(aic_count, len(core_types)):
        slots[core_id] = "AIV0" if (core_id - aic_count) % 2 == 0 else "AIV1"
    return slots


def _slot(row: dict[str, Any], active: list[str], physical_slots: dict[int, str]) -> str:
    if "subtask_slot" in row:
        value = int(row["subtask_slot"])
        if 0 <= value < len(SLOTS):
            return SLOTS[value]
    if row.get("core_type") == "aic":
        return "AIC"
    aiv = [slot for slot in active if slot.startswith("AIV")]
    if len(aiv) == 1:
        return aiv[0]
    physical_slot = physical_slots.get(int(row.get("core_id", -1)))
    if physical_slot in aiv:
        return physical_slot
    raise ContractError(
        "capture cannot distinguish AIV0/AIV1; collect HBG execution identities "
        "or provide validated tensormap_and_ringbuffer topology metadata"
    )


def _collection_environment(capture_dir: Path) -> dict[str, Any] | None:
    for parent in (capture_dir, *capture_dir.parents):
        path = parent / "collection_run.json"
        if not path.is_file():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        environment = record.get("npu_environment")
        if isinstance(environment, dict):
            return environment
        return None
    return None
def _control_outputs(
    task: dict[str, Any], task_name: str, adapter: Any | None = None
) -> list[dict[str, Any]]:
    if adapter is not None:
        detector = getattr(adapter, "profile_control_outputs", None)
        if callable(detector):
            outputs = detector(task, task_name)
            if not isinstance(outputs, list) or any(not isinstance(item, dict) for item in outputs):
                raise ContractError("model adapter profile_control_outputs must return a list of objects")
            return outputs
    if not SAMPLE_RE.search(task_name):
        return []
    outputs = []
    for arg in task.get("args", []):
        if str(arg.get("type", "")).upper() not in {"OUTPUT", "OUTPUT_EXISTING", "INOUT"}:
            continue
        if str(arg.get("dtype", "")).upper() != "INT32":
            continue
        shape = arg.get("shape", [])
        if not isinstance(shape, list) or len(shape) < 2:
            continue
        outputs.append(
            {
                "name": "sampled_ids",
                "role": "control",
                "dtype": "int32",
                "shape": shape,
                "arg_index": int(arg["idx"]),
            }
        )
    return outputs


def main() -> int:
    args = parse_args()
    try:
        capture_dir = args.capture_dir.resolve()
        deps_path = _one(capture_dir, "deps.json", args.deps)
        swimlane_path = _one(capture_dir, "chip_swimlane_records.json", args.swimlane)
        name_path = _one(capture_dir, "name_map*.json", args.name_map)
        deps = json.loads(deps_path.read_text(encoding="utf-8"))
        converter = _load_converter()
        decoded = converter.read_perf_data(swimlane_path)
        level = int(decoded.get("chip_swimlane_level", 0))
        if args.require_level4 and level != 4:
            raise ContractError(f"level-4 capture required, got level {level}")
        names = _name_map(name_path)
        adapter = load_bridge_module()
        exact_features = _features(args.features_json)
        features = exact_features
        if args.latency_features_json is not None:
            if adapter is None:
                raise ContractError("--latency-features-json requires a model adapter")
            validate_projection = getattr(
                adapter, "validate_latency_feature_projection", None
            )
            if not callable(validate_projection):
                raise ContractError(
                    "model adapter has no validate_latency_feature_projection extension"
                )
            features = _features(args.latency_features_json)
            projection_error = validate_projection(exact_features, features)
            if projection_error is not None:
                raise ContractError(
                    f"invalid latency feature projection: {projection_error}"
                )
        program = _program_name(capture_dir, args.program)
        workload_id, workload_identity = _workload_identity(capture_dir, args.workload_id)
        chip_rank = _capture_rank(capture_dir)
        environment = _collection_environment(capture_dir)
        physical_slots = _physical_slot_map(swimlane_path, decoded)

        dep_tasks = deps.get("tasks")
        if not isinstance(dep_tasks, list):
            raise ContractError("deps.json has no tasks array")
        dep_by_id = {_task_id(task.get("task_id")): task for task in dep_tasks}
        dependencies: dict[int, set[int]] = defaultdict(set)
        external_dependencies: dict[int, set[int]] = defaultdict(set)
        for edge in deps.get("edges", []):
            predecessor = _task_id(edge.get("pred"))
            successor = _task_id(edge.get("succ"))
            if successor not in dep_by_id:
                raise ContractError(f"dependency successor {successor} is absent from deps tasks")
            target = dependencies if predecessor in dep_by_id else external_dependencies
            target[successor].add(predecessor)

        timed: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for row in decoded.get("tasks", []):
            timed[_task_id(row["task_id"])][int(row.get("run_epoch", 0))].append(row)

        normalized_tasks = []
        incomplete_rows: list[str] = []
        for task_id, task in sorted(dep_by_id.items()):
            kernel_ids = [int(value) for value in task.get("kernel_ids", [-1, -1, -1])]
            if len(kernel_ids) != 3:
                raise ContractError(f"task {task_id} has invalid kernel_ids")
            active = [slot for slot, func_id in zip(SLOTS, kernel_ids) if func_id >= 0]
            kernel_names_by_subslot = {
                slot: names.get(func_id, f"func_{func_id}")
                for slot, func_id in zip(SLOTS, kernel_ids)
                if func_id >= 0
            }
            kernel_names = list(kernel_names_by_subslot.values())
            task_name = "+".join(kernel_names) if kernel_names else f"task_{task_id}"
            block_num = max(1, int(task.get("block_num", 1)))
            duration_samples: list[float] = []
            slot_samples: dict[str, list[float]] = defaultdict(list)
            for epoch, rows in sorted(timed.get(task_id, {}).items()):
                by_slot: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for row in rows:
                    if row.get("executed", True):
                        by_slot[_slot(row, active, physical_slots)].append(row)
                expected = block_num * len(active)
                if len(rows) != expected:
                    incomplete_rows.append(f"{task_id}@{epoch}:{len(rows)}/{expected}")
                    continue
                epoch_slot_values = {}
                for slot in active:
                    values = [float(row["duration_us"]) for row in by_slot.get(slot, [])]
                    if len(values) != block_num:
                        incomplete_rows.append(f"{task_id}@{epoch}:{slot}:{len(values)}/{block_num}")
                        epoch_slot_values = {}
                        break
                    slot_samples[slot].extend(values)
                    epoch_slot_values[slot] = max(values)
                if not epoch_slot_values and active:
                    continue
                if epoch_slot_values:
                    duration_samples.append(max(epoch_slot_values.values()))

            outputs = _control_outputs(task, task_name, adapter)
            roles = ["control"] if outputs else []
            if not active:
                kind = "synchronization"
                resource_shape = "NONE"
            else:
                kind = "communication" if any(COMM_RE.search(name) for name in kernel_names) else "compute"
                resource_shape = "MIX" if len(active) > 1 else ("AIC" if active == ["AIC"] else "AIV")
            normalized_tasks.append(
                {
                    "task_id": str(task_id),
                    "latency_site_id": str(task_id),
                    "task_name": task_name,
                    "program": program,
                    "phase": args.phase,
                    "kind": kind,
                    "resource_shape": resource_shape,
                    "block_num": block_num,
                    "active_subslots": active,
                    "kernel_ids": kernel_ids,
                    "kernel_names": kernel_names,
                    "kernel_names_by_subslot": kernel_names_by_subslot,
                    "dependencies": [str(value) for value in sorted(dependencies.get(task_id, set()))],
                    "tensor_roles": roles,
                    "features": features,
                    "duration_samples_us": duration_samples,
                    "subslot_duration_samples_us": dict(slot_samples),
                    "outputs": outputs,
                    "metadata": {
                        "latency_site_id": str(task_id),
                        **({"chip_rank": chip_rank} if chip_rank is not None else {}),
                        "scope": task.get("scope"),
                        "args": task.get("args", []),
                        "external_dependencies": [
                            str(value) for value in sorted(external_dependencies.get(task_id, set()))
                        ],
                    },
                }
            )

        if args.control_evidence_json is not None:
            if adapter is None:
                raise ContractError("--control-evidence-json requires a model adapter")
            apply_evidence = getattr(adapter, "apply_profile_control_evidence", None)
            if not callable(apply_evidence):
                raise ContractError(
                    "model adapter has no apply_profile_control_evidence extension"
                )
            evidence = _json_object(
                args.control_evidence_json, "--control-evidence-json"
            )
            apply_evidence(normalized_tasks, evidence)

        raw_manifest = {
            "model": {"family": args.model_family, "model_id": args.model_id},
            "source": {
                "kind": "npu_chip_swimlane",
                "npu_measured": True,
                "capture_dir": str(capture_dir),
                "deps": str(deps_path),
                "swimlane": str(swimlane_path),
                "name_map": str(name_path),
                "chip_swimlane_level": level,
                "workload_id": workload_id,
                "workload_identity": workload_identity,
                "exact_runtime_features": exact_features,
                "latency_features_projected": args.latency_features_json is not None,
                **({"chip_rank": chip_rank} if chip_rank is not None else {}),
                **(
                    {"control_evidence": evidence}
                    if args.control_evidence_json is not None
                    else {}
                ),
                **({"environment": environment} if environment is not None else {}),
            },
            "metadata": {
                "runtime": decoded.get("runtime"),
                "program": program,
                "exact_runtime_features": exact_features,
                "latency_features": features,
                **({"chip_rank": chip_rank} if chip_rank is not None else {}),
                "incomplete_physical_rows": incomplete_rows,
                "external_predecessor_task_ids": [
                    str(value)
                    for value in sorted(
                        {value for task_values in external_dependencies.values() for value in task_values}
                    )
                ],
            },
            "tasks": normalized_tasks,
        }
        manifest = normalize_profile_manifest(raw_manifest)
        kernel_groups: dict[str, dict[str, Any]] = {}
        for task in manifest["tasks"]:
            for slot, func_id in zip(SLOTS, task["kernel_ids"]):
                if int(func_id) < 0:
                    continue
                kernel_name = task.get("kernel_names_by_subslot", {}).get(slot)
                if not kernel_name:
                    raise ContractError(
                        f"task {task['task_id']} has no kernel name for active slot {slot}"
                    )
                key = kernel_shape_key(kernel_name, task)
                signature = kernel_shape_signature(kernel_name, task)
                latency_context = _kernel_latency_context(adapter, kernel_name, features)
                group = kernel_groups.setdefault(
                    key,
                    {
                        "kernel_shape_key": key,
                        "signature": signature,
                        **(
                            {"latency_context": latency_context}
                            if latency_context is not None
                            else {}
                        ),
                        "duration_samples_us": [],
                        "observed_func_ids": set(),
                        "observed_subslots": set(),
                        "observed_block_nums": set(),
                        "invocation_count": 0,
                        "example_task_ids": [],
                    },
                )
                if group["signature"] != signature:
                    raise ContractError(f"kernel shape key collision for {key}")
                if group.get("latency_context") != latency_context:
                    raise ContractError(
                        f"kernel latency context collision within one capture for {key}"
                    )
                group["duration_samples_us"].extend(
                    float(value)
                    for value in task.get("subslot_duration_samples_us", {}).get(slot, [])
                )
                group["observed_func_ids"].add(int(func_id))
                group["observed_subslots"].add(slot)
                group["observed_block_nums"].add(int(task["block_num"]))
                group["invocation_count"] += 1
                if len(group["example_task_ids"]) < 8:
                    group["example_task_ids"].append(str(task["task_id"]))
        kernel_samples = []
        for key in sorted(kernel_groups):
            group = kernel_groups[key]
            kernel_samples.append(
                {
                    **{name: value for name, value in group.items() if not isinstance(value, set)},
                    "observed_func_ids": sorted(group["observed_func_ids"]),
                    "observed_subslots": sorted(group["observed_subslots"]),
                    "observed_block_nums": sorted(group["observed_block_nums"]),
                    "workload_id": manifest["source"]["workload_id"],
                }
            )
        kernel_manifest = {
            "schema_version": 1,
            "kind": "pypto_kernel_profile",
            "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
            "source": manifest["source"],
            "kernel_samples": kernel_samples,
        }
        if args.separate_kernel_profile:
            manifest["metadata"]["control_flow_only"] = True
            manifest["metadata"]["performance_profile"] = "kernel_profile.json"
            for task in manifest["tasks"]:
                task["duration_samples_us"] = []
                task["subslot_duration_samples_us"] = {}
    except (OSError, ValueError, ImportError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    measured = sum(bool(task["duration_samples_us"]) for task in manifest["tasks"])
    measured_kernels = sum(bool(item["duration_samples_us"]) for item in kernel_samples)
    coverage = {
        "schema_version": 1,
        "task_count": len(manifest["tasks"]),
        "measured_task_count": measured,
        "unmeasured_task_count": len(manifest["tasks"]) - measured,
        "kernel_shape_count": len(kernel_samples),
        "measured_kernel_shape_count": measured_kernels,
        "unmeasured_kernel_shape_count": len(kernel_samples) - measured_kernels,
        "incomplete_physical_rows": incomplete_rows,
        "complete": (
            not incomplete_rows
            and measured_kernels > 0
            and (args.separate_kernel_profile or measured > 0)
        ),
        "control_flow_only": args.separate_kernel_profile,
        "npu_accessed": False,
        "source_npu_measured": True,
    }
    write_json(args.output / "profile_manifest.json", manifest)
    write_json(args.output / "kernel_profile.json", kernel_manifest)
    write_json(args.output / "coverage.json", coverage)
    print(args.output / "profile_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
