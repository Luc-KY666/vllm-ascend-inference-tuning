#!/usr/bin/env python3
"""Compile task-level profile DAGs into an a2a3 timewarp plan."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SLOTS = ("AIC", "AIV0", "AIV1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-plan", type=Path, required=True)
    parser.add_argument("--graph-timing", type=Path)
    parser.add_argument(
        "--step-timing",
        type=Path,
        help="feature-conditioned scheduler-step wall timing evidence (JSONL)",
    )
    parser.add_argument(
        "--require-graph-timing",
        action="store_true",
        help="fail unless request-level per-program graph timing evidence is available",
    )
    parser.add_argument(
        "--require-step-timing",
        action="store_true",
        help="fail unless every request graph feature has scheduler-step evidence",
    )
    parser.add_argument(
        "--graph-timing-max-first-sample-ratio",
        type=float,
        default=1.5,
        help="reject a first graph sample as warmup when it exceeds the remaining median by this ratio",
    )
    parser.add_argument(
        "--diagnostic-analytical-graph",
        action="store_true",
        help=(
            "diagnostic-only: replace causal kernel delays with zero-duration stubs "
            "and an analytical graph deadline; never acceptance eligible"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aic-clusters", type=int, default=20)
    parser.add_argument(
        "--prefer-capture-role",
        action="append",
        default=[],
        help="override capture-role priority for legacy sleep plans; repeat as needed",
    )
    return parser.parse_args()


def _task_sort_key(task_id: str) -> tuple[int, str]:
    try:
        return int(task_id), task_id
    except ValueError:
        return sys.maxsize, task_id


def _graph_signature(tasks: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return sorted(
        (
            str(task["task_id"]),
            tuple(sorted(str(value) for value in task.get("dependencies", []))),
            tuple(int(value) for value in task.get("kernel_ids", [-1, -1, -1])),
            int(task.get("block_num", 1)),
            str(task.get("resource_shape", "DUMMY")),
        )
        for task in tasks
    )


def _bqp_feature_coordinates(features: dict[str, Any]) -> tuple[int, int, int] | None:
    """Return canonical B/Q/P coordinates for a validated homogeneous shape."""
    try:
        batch = int(features["effective_batch"])
        if "bqp_query_tokens" in features or "bqp_position" in features:
            query = int(features["bqp_query_tokens"])
            position = int(features["bqp_position"])
        elif features.get("shape_kind") == "homogeneous":
            query = int(features["tokens_per_slot"])
            position = int(features["position"])
        else:
            signature = features.get("slot_signature")
            if not isinstance(signature, list) or len(signature) != batch or not signature:
                return None
            first = signature[0]
            query = int(first["token_count"])
            position = int(first["position"])
            homogeneous_fields = (
                "phase",
                "token_count",
                "position",
                "end_position",
                "completes_prefill",
                "sampling",
            )
            if any(
                any(row.get(name) != first.get(name) for name in homogeneous_fields)
                for row in signature
            ):
                return None
            if any(int(row.get("state_slot", -1)) != index for index, row in enumerate(signature)):
                return None
            if int(features.get("actual_rows", -1)) != batch * query:
                return None
            if int(features.get("max_request_tokens", -1)) != query:
                return None
            if int(features.get("max_position", -1)) != position + query:
                return None
    except (KeyError, TypeError, ValueError):
        return None
    if batch < 1 or query < 1 or position < 0:
        return None
    return batch, query, position


def _dispatch_feature_key(features: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    dispatch_fields = {
        "active_batch",
        "active_tokens",
        "kv_length",
        "selection_k",
        "program",
        "phase",
        "tp_world_size",
        "mtp_tokens",
        "prefix_cache",
        "sampling",
        "request_bucket",
        "effective_batch",
        "actual_rows",
        "allocated_rows",
        "max_request_tokens",
        "max_position",
        "decision_rows",
    }
    coordinates = _bqp_feature_coordinates(features)
    if coordinates is None:
        return tuple(
            sorted(
                (str(name), value)
                for name, value in features.items()
                if str(name) in dispatch_fields
            )
        )
    batch, query, position = coordinates
    common_fields = {
        "program",
        "phase",
        "tp_world_size",
        "mtp_tokens",
        "prefix_cache",
        "sampling",
        "request_bucket",
        "decision_rows",
        "prefill_chunk_limit",
    }
    canonical = {
        str(name): value
        for name, value in features.items()
        if str(name) in common_fields
    }
    canonical.update(
        {
            "effective_batch": batch,
            "bqp_query_tokens": query,
            "bqp_position": position,
        }
    )
    return tuple(sorted(canonical.items()))


def _select_variant_features(
    variants: list[dict[str, Any]], task_features: dict[str, Any]
) -> dict[str, Any] | None:
    requested = _dispatch_feature_key(task_features)
    if not requested:
        return None
    exact = [
        dict(variant.get("features", {}))
        for variant in variants
        if _dispatch_feature_key(dict(variant.get("features", {}))) == requested
    ]
    if len(exact) == 1:
        return exact[0]
    return None


def _duration_model_for_task(
    model: dict[str, Any], task_features: dict[str, Any]
) -> dict[str, Any]:
    selected = _select_variant_features(model.get("feature_variants", []), task_features)
    if selected is None:
        return model
    for variant in model.get("feature_variants", []):
        if dict(variant.get("features", {})) == selected:
            return variant
    return model


def _graph_feature_key(task: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return _dispatch_feature_key(dict(task.get("features", {})))


def _select_graph_variants(
    plan: dict[str, Any], preferred_roles: list[str] | None = None
) -> dict[str, list[tuple[tuple[tuple[str, Any], ...], list[dict[str, Any]]]]]:
    preferred = [
        str(value)
        for value in (
            preferred_roles
            if preferred_roles
            else (plan.get("preferred_capture_roles") or [])
        )
    ]
    by_program_key: dict[
        tuple[str, tuple[tuple[str, Any], ...]], list[tuple[str, list[dict[str, Any]]]]
    ] = defaultdict(list)
    for raw_path in plan.get("source_profile_manifests", []):
        manifest = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        grouped: dict[
            tuple[str, str, tuple[tuple[str, Any], ...]], list[dict[str, Any]]
        ] = defaultdict(list)
        for task in manifest.get("tasks", []):
            program = str(task.get("program", "default"))
            role = str(task.get("features", {}).get("capture_role", ""))
            grouped[(program, role, _graph_feature_key(task))].append(task)
        for (program, role, key), tasks in grouped.items():
            by_program_key[(program, key)].append((role, tasks))

    selected: dict[str, list[tuple[tuple[tuple[str, Any], ...], list[dict[str, Any]]]]] = defaultdict(list)
    for (program, key), candidates in sorted(by_program_key.items()):
        roles = [role for role, _ in candidates]
        role = next((candidate for candidate in preferred if candidate in roles), None)
        if role is None:
            role = roles[0] if len(set(roles)) == 1 else None
        if role is None:
            model_roles = {
                str(value)
                for model in plan.get("kernel_models", [])
                if str(model.get("program")) == program
                for value in model.get("selected_capture_roles", [])
                if str(value) in roles
            }
            if len(model_roles) == 1:
                role = next(iter(model_roles))
        if role is None:
            raise ValueError(
                f"cannot select one capture role for {program} feature={dict(key)}: "
                f"roles={sorted(set(roles))}"
            )
        chosen = next(tasks for candidate_role, tasks in candidates if candidate_role == role)
        signature = _graph_signature(chosen)
        if any(_graph_signature(tasks) != signature for _, tasks in candidates):
            raise ValueError(
                f"independent {program}/{role} captures have different DAGs "
                f"for feature={dict(key)}"
            )
        selected[program].append((key, chosen))
    return dict(selected)


def _select_graphs(
    plan: dict[str, Any], preferred_roles: list[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    variants = _select_graph_variants(plan, preferred_roles)
    selected = {}
    for program, candidates in variants.items():
        if len(candidates) != 1:
            raise ValueError(
                f"multiple feature-conditioned DAGs for {program}; use timewarp variants"
            )
        selected[program] = candidates[0][1]
    return selected



def _duration_vector(
    model: dict[str, Any], slot: str, block_num: int, program: str, task_id: str
) -> list[float]:
    if model.get("block_duration_us_by_subslot") or model.get("block_duration_mapping"):
        raise ValueError(
            "block-indexed durations are forbidden; duration inputs are kernel name and ordered input shapes only"
        )
    result = [float(model["duration_us"])] * block_num
    if any(not math.isfinite(value) or value < 0 for value in result):
        raise ValueError(f"invalid block duration for {program}:{task_id}:{slot}")
    return result


def _schedule_graph(
    program: str,
    tasks: list[dict[str, Any]],
    models: dict[tuple[str, int], dict[str, Any]],
    clusters: int,
    preserved_children: set[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    if clusters <= 0:
        raise ValueError("aic-clusters must be positive")
    task_by_id = {str(task["task_id"]): task for task in tasks}
    preserved = preserved_children or set()
    if len(task_by_id) != len(tasks):
        raise ValueError(f"duplicate task id in {program}")
    dependencies: dict[str, list[str]] = {}
    consumers: dict[str, list[str]] = defaultdict(list)
    pending: dict[str, int] = {}
    for task_id, task in task_by_id.items():
        deps = [str(value) for value in task.get("dependencies", [])]
        missing = [value for value in deps if value not in task_by_id]
        if missing:
            raise ValueError(f"{program}:{task_id} has missing local dependencies {missing[:4]}")
        dependencies[task_id] = deps
        pending[task_id] = len(deps)
        for predecessor in deps:
            consumers[predecessor].append(task_id)

    aic_available = [0.0] * clusters
    aiv_available = [0.0] * (2 * clusters)
    finishes: dict[str, float] = {}
    ready: list[tuple[float, tuple[int, str], str]] = []
    for task_id, count in pending.items():
        if count == 0:
            heapq.heappush(ready, (0.0, _task_sort_key(task_id), task_id))

    modeled_tasks = 0
    modeled_blocks = 0
    while ready:
        dependency_ready, _, task_id = heapq.heappop(ready)
        task = task_by_id[task_id]
        block_num = int(task.get("block_num", 1))
        if block_num <= 0:
            raise ValueError(f"{program}:{task_id} has invalid block_num")
        kernel_ids = [int(value) for value in task.get("kernel_ids", [-1, -1, -1])]
        active = [
            (slot, func_id)
            for slot, func_id in zip(SLOTS, kernel_ids)
            if func_id >= 0 and (program, func_id) not in preserved
        ]
        if not active:
            task_finish = dependency_ready
        else:
            vectors = {}
            for slot, func_id in active:
                model = models.get((program, func_id))
                if model is None:
                    raise ValueError(
                        f"no runtime model for {program}:{task_id}:{slot}/func_id={func_id}"
                    )
                model = _duration_model_for_task(model, dict(task.get("features", {})))
                vectors[slot] = _duration_vector(model, slot, block_num, program, task_id)
            block_finishes = []
            slots = {slot for slot, _ in active}
            for block_idx in range(block_num):
                if slots == {"AIC"}:
                    core = min(range(clusters), key=lambda index: (aic_available[index], index))
                    start = max(dependency_ready, aic_available[core])
                    finish = start + vectors["AIC"][block_idx]
                    aic_available[core] = finish
                elif slots <= {"AIV0", "AIV1"} and len(slots) == 1:
                    core = min(
                        range(2 * clusters), key=lambda index: (aiv_available[index], index)
                    )
                    slot = next(iter(slots))
                    start = max(dependency_ready, aiv_available[core])
                    finish = start + vectors[slot][block_idx]
                    aiv_available[core] = finish
                else:
                    cluster = min(
                        range(clusters),
                        key=lambda index: (
                            max(
                                aic_available[index] if "AIC" in slots else 0.0,
                                aiv_available[2 * index] if "AIV0" in slots else 0.0,
                                aiv_available[2 * index + 1] if "AIV1" in slots else 0.0,
                            ),
                            index,
                        ),
                    )
                    start = max(
                        dependency_ready,
                        aic_available[cluster] if "AIC" in slots else 0.0,
                        aiv_available[2 * cluster] if "AIV0" in slots else 0.0,
                        aiv_available[2 * cluster + 1] if "AIV1" in slots else 0.0,
                    )
                    lane_finishes = []
                    if "AIC" in slots:
                        aic_available[cluster] = start + vectors["AIC"][block_idx]
                        lane_finishes.append(aic_available[cluster])
                    if "AIV0" in slots:
                        aiv_available[2 * cluster] = start + vectors["AIV0"][block_idx]
                        lane_finishes.append(aiv_available[2 * cluster])
                    if "AIV1" in slots:
                        aiv_available[2 * cluster + 1] = start + vectors["AIV1"][block_idx]
                        lane_finishes.append(aiv_available[2 * cluster + 1])
                    finish = max(lane_finishes)
                block_finishes.append(finish)
            task_finish = max(block_finishes)
            modeled_tasks += 1
            modeled_blocks += block_num * len(active)
        finishes[task_id] = task_finish
        for consumer in consumers[task_id]:
            pending[consumer] -= 1
            if pending[consumer] == 0:
                consumer_ready = max(finishes[value] for value in dependencies[consumer])
                heapq.heappush(ready, (consumer_ready, _task_sort_key(consumer), consumer))

    if len(finishes) != len(tasks):
        blocked = sorted(set(task_by_id) - set(finishes), key=_task_sort_key)
        raise ValueError(f"cycle or unresolved graph in {program}: {blocked[:8]}")
    return {
        "program": program,
        "duration_us": max(finishes.values(), default=0.0),
        "task_count": len(tasks),
        "modeled_task_count": modeled_tasks,
        "modeled_block_count": modeled_blocks,
        "aic_clusters": clusters,
        "scheduler": "deterministic_task_dag_resource_list_v1",
    }


def _apply_graph_timing_evidence(
    graph_models: list[dict[str, Any]],
    graph_timing_path: Path | None,
    require_graph_timing: bool,
    first_sample_ratio: float,
) -> list[dict[str, Any]]:
    if first_sample_ratio <= 1.0 or not math.isfinite(first_sample_ratio):
        raise ValueError("graph-timing-max-first-sample-ratio must be finite and > 1")
    if graph_timing_path is None:
        if require_graph_timing:
            raise ValueError("request-level graph timing evidence is required")
        return graph_models
    try:
        raw_lines = graph_timing_path.read_text(encoding="ascii").splitlines()
    except OSError as error:
        raise ValueError(f"cannot read graph timing evidence: {graph_timing_path}: {error}") from error
    by_program_feature: dict[tuple[str, tuple[tuple[str, Any], ...]], list[float]] = defaultdict(list)
    legacy_by_program: dict[str, list[float]] = defaultdict(list)
    for line_number, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            program = str(record["program"])
            duration = float(record["wall_us"])
            selected_features = record.get("selected_features")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid graph timing record at line {line_number}") from error
        if not program or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"invalid graph timing record at line {line_number}")
        if selected_features is None:
            legacy_by_program[program].append(duration)
        elif isinstance(selected_features, dict):
            key = _dispatch_feature_key(selected_features)
            by_program_feature[(program, key)].append(duration)
        else:
            raise ValueError(f"invalid selected_features at line {line_number}")

    models_by_program: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for model in graph_models:
        models_by_program[str(model["program"])].append(model)

    result = []
    for original in graph_models:
        model = dict(original)
        program = str(model["program"])
        feature_key = _dispatch_feature_key(dict(model.get("features", {})))
        if program == "zero_state" and dict(model.get("features", {})).get("program") == "zero":
            model["duration_source"] = "lifecycle_task_dag"
            model["task_model_duration_us"] = float(model["duration_us"])
            model["host_overhead_us"] = 0.0
            model["duration_evidence"] = None
            model["graph_timing_exempt_reason"] = "zero lifecycle has no request-level graph"
            model["timing_sample_count"] = 0
            model["timing_rejected_warmup_count"] = 0
            result.append(model)
            continue
        samples = list(by_program_feature.get((program, feature_key), []))
        if not samples and len(models_by_program[program]) == 1:
            samples = list(legacy_by_program.get(program, []))
        if len(models_by_program[program]) > 1 and not samples:
            roles = [str(value) for value in model.get("capture_roles", [])]
            if not roles or not all(
                role.startswith("initialization_warmup") for role in roles
            ):
                raise ValueError(
                    f"no feature-conditioned graph timing evidence for {program} "
                    f"features={dict(feature_key)} roles={roles}"
                )
        if len(samples) > 1:
            remaining_median = statistics.median(samples[1:])
            if samples[0] > first_sample_ratio * remaining_median:
                samples = samples[1:]
                rejected = 1
            else:
                rejected = 0
        else:
            rejected = 0
        if not samples:
            roles = [str(value) for value in model.get("capture_roles", [])]
            if roles and all(role.startswith("initialization_warmup") for role in roles):
                model["duration_source"] = "task_dag_initialization"
                model["task_model_duration_us"] = float(model["duration_us"])
                model["host_overhead_us"] = 0.0
                model["duration_evidence"] = None
                model["timing_sample_count"] = 0
                model["timing_rejected_warmup_count"] = 0
                result.append(model)
                continue
            raise ValueError(
                f"no request-level graph timing evidence for {program} "
                f"features={dict(feature_key)} roles={roles}"
            )
        measured = statistics.median(samples)
        task_duration = float(model["duration_us"])
        if measured < task_duration:
            raise ValueError(
                f"graph timing for {program} features={dict(feature_key)} "
                f"({measured:.3f} us) is below task-DAG duration ({task_duration:.3f} us)"
            )
        model["duration_us"] = measured
        model["task_model_duration_us"] = task_duration
        model["host_overhead_us"] = measured - task_duration
        model["duration_source"] = "request_graph_wall_median"
        model["duration_evidence"] = str(graph_timing_path.resolve())
        model["timing_sample_count"] = len(samples)
        model["timing_rejected_warmup_count"] = rejected
        result.append(model)
    return result


def _apply_step_timing_evidence(
    graph_models: list[dict[str, Any]],
    step_timing_path: Path | None,
    require_step_timing: bool,
) -> list[dict[str, Any]]:
    if step_timing_path is None:
        if require_step_timing:
            raise ValueError("scheduler-step timing evidence is required")
        return []
    try:
        raw_lines = step_timing_path.read_text(encoding="ascii").splitlines()
    except OSError as error:
        raise ValueError(
            f"cannot read scheduler-step timing evidence: {step_timing_path}: {error}"
        ) from error
    samples: dict[tuple[tuple[str, Any], ...], list[float]] = defaultdict(list)
    rejected_warmups: dict[tuple[tuple[str, Any], ...], int] = defaultdict(int)
    for line_number, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            features = dict(record["selected_features"])
            if "slot_signature" in record:
                features["slot_signature"] = record["slot_signature"]
            if "batch_shape_schema" in record:
                features["batch_shape_schema"] = record["batch_shape_schema"]
            duration = float(record["wall_us"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid scheduler-step timing record at line {line_number}") from error
        if not isinstance(features, dict) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"invalid scheduler-step timing record at line {line_number}")
        eligible = record.get("measurement_eligible", True)
        if not isinstance(eligible, bool):
            raise ValueError(
                f"scheduler-step measurement_eligible must be boolean at line {line_number}"
            )
        key = _dispatch_feature_key(features)
        if not eligible:
            rejected_warmups[key] += 1
            continue
        samples[key].append(duration)

    graph_duration_by_feature: dict[tuple[tuple[str, Any], ...], float] = defaultdict(float)
    features_by_key: dict[tuple[tuple[str, Any], ...], dict[str, Any]] = {}
    for model in graph_models:
        features = dict(model.get("features", {}))
        if features.get("program") != "target":
            continue
        key = _dispatch_feature_key(features)
        features_by_key[key] = features
        graph_duration_by_feature[key] += float(model["duration_us"])

    if require_step_timing:
        missing = [dict(key) for key in features_by_key if key not in samples]
        if missing:
            raise ValueError(f"missing scheduler-step timing evidence for {missing}")

    result = []
    for key, values in sorted(samples.items(), key=lambda item: repr(item[0])):
        if key not in features_by_key:
            raise ValueError(f"scheduler-step evidence has no graph feature variant: {dict(key)}")
        if len(values) < 3:
            raise ValueError(
                f"scheduler-step evidence requires at least 3 samples for {dict(key)}"
            )
        measured = statistics.median(values)
        graph_duration = graph_duration_by_feature[key]
        if measured < graph_duration:
            raise ValueError(
                f"scheduler-step timing for {dict(key)} ({measured:.3f} us) "
                f"is below graph duration ({graph_duration:.3f} us)"
            )
        result.append(
            {
                "features": features_by_key[key],
                "duration_us": measured,
                "graph_duration_us": graph_duration,
                "host_control_budget_us": measured - graph_duration,
                "duration_source": "scheduler_step_wall_median",
                "duration_evidence": str(step_timing_path.resolve()),
                "timing_sample_count": len(values),
                "timing_rejected_warmup_count": rejected_warmups.get(key, 0),
            }
        )
    return result


def build_timewarp_plan(
    plan: dict[str, Any],
    clusters: int,
    preferred_roles: list[str] | None = None,
    graph_timing_path: Path | None = None,
    require_graph_timing: bool = False,
    first_sample_ratio: float = 1.5,
    step_timing_path: Path | None = None,
    require_step_timing: bool = False,
    diagnostic_analytical_graph: bool = False,
) -> dict[str, Any]:
    if plan.get("schema_version") != 1:
        raise ValueError("sleep plan must use schema_version 1")
    if plan.get("execution_mode") != "sleep" or plan.get("backend") != "a2a3":
        raise ValueError("timewarp requires an a2a3 sleep plan")
    if not plan.get("coverage", {}).get("runtime_stub_ready", False):
        raise ValueError("sleep plan is not runtime-stub-ready")
    timing_override_requested = any(
        (
            graph_timing_path is not None,
            require_graph_timing,
            step_timing_path is not None,
            require_step_timing,
        )
    )
    if timing_override_requested and not diagnostic_analytical_graph:
        raise ValueError(
            "graph/step wall timing cannot drive a causal timewarp plan; "
            "native timing is validation evidence only"
        )
    models = {
        (str(model["program"]), int(model["func_id"])): model
        for model in plan.get("kernel_models", [])
    }
    preserved_children = {
        (program, int(func_id))
        for value in plan.get("coverage", {}).get("preserved_compiled_callable_ids", [])
        for program, separator, func_id in [str(value).partition(":")]
        if separator
    }
    result = dict(plan)
    result["execution_mode"] = "timewarp"
    graph_variants = _select_graph_variants(plan, preferred_roles)
    graph_models = []
    for program, variants in sorted(graph_variants.items()):
        for feature_key, tasks in variants:
            model = _schedule_graph(
                program, tasks, models, clusters, preserved_children
            )
            model["features"] = dict(feature_key)
            model["capture_roles"] = sorted(
                {
                    str(task.get("features", {}).get("capture_role", ""))
                    for task in tasks
                }
            )
            graph_models.append(model)
    if diagnostic_analytical_graph:
        graph_models = _apply_graph_timing_evidence(
            graph_models,
            graph_timing_path,
            require_graph_timing,
            first_sample_ratio,
        )
        step_models = _apply_step_timing_evidence(
            graph_models, step_timing_path, require_step_timing
        )
    else:
        step_models = []
    result["timewarp"] = {
        "clock": "CLOCK_MONOTONIC+non_decreasing_global_offset",
        "execution_strategy": (
            "diagnostic_zero_duration_analytical_graph"
            if diagnostic_analytical_graph
            else "native_control_flow_causal_kernel_delay"
        ),
        "acceptance_eligible": not diagnostic_analytical_graph,
        "native_wall_timing_used": False,
        "sleep_oracle_required": True,
        "graph_models": graph_models,
        "step_models": step_models,
    }
    return result


def main() -> int:
    args = parse_args()
    try:
        plan = json.loads(args.sleep_plan.read_text(encoding="utf-8"))
        result = build_timewarp_plan(
            plan,
            args.aic_clusters,
            args.prefer_capture_role,
            args.graph_timing,
            args.require_graph_timing,
            args.graph_timing_max_first_sample_ratio,
            args.step_timing,
            args.require_step_timing,
            args.diagnostic_analytical_graph,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
