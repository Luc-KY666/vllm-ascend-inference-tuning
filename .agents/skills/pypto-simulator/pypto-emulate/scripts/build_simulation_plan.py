#!/usr/bin/env python3
"""Build a sleep-only PyPTO task simulation and strict coverage plan."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from kernel_shape_latency import KernelShapeResolutionError, resolve_kernel_shape
from model_adapter import load_bridge_module
from pypto_contract import (
    ContractError,
    canonical_json,
    kernel_shape_key,
    kernel_shape_signature,
    latency_group_key,
    latency_key,
    read_json,
    sampled_id_outputs,
    should_intercept,
    validate_profile_manifest,
    write_json,
)

SLOT_ORDER = ("AIC", "AIV0", "AIV1")
ESTIMATORS = ("median", "mean", "rms", "trimmed_mean", "p75", "p90", "p95")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-manifest", type=Path, action="append", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampled-token-id", type=int, default=1)
    parser.add_argument(
        "--duration-estimator",
        choices=ESTIMATORS,
        default="median",
        help="profile-derived point estimator used for simulated child duration",
    )
    parser.add_argument(
        "--kernel-duration-estimator",
        action="append",
        default=[],
        metavar="KERNEL_NAME=ESTIMATOR",
        help="override the scalar estimator for one exact kernel name; repeat as needed",
    )
    parser.add_argument(
        "--program-duration-estimator",
        action="append",
        default=[],
        metavar="PROGRAM=ESTIMATOR",
        help="override duration estimator for one program; repeat as needed",
    )
    parser.add_argument(
        "--feature-duration-estimator",
        action="append",
        default=[],
        metavar="PROGRAM:FEATURE=VALUE=ESTIMATOR",
        help="override estimator for an exact measured feature coordinate",
    )
    parser.add_argument(
        "--prefer-capture-role",
        action="append",
        default=[],
        help=(
            "prefer candidates with this exact features.capture_role when a callable "
            "also appears in other lifecycle phases; repeat for multiple roles"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("a2a3",),
        default="a2a3",
        help="target real a2a3 NPU child replacements; sleep and timewarp share this backend",
    )
    parser.add_argument(
        "--replace-unmodeled-children",
        action="store_true",
        help=(
            "add zero-duration replacement entries for callable children present in the compiled "
            "kernel_config.py but absent from profile evidence; marks the plan non-strict"
        ),
    )
    parser.add_argument(
        "--preserve-child",
        action="append",
        default=[],
        metavar="PROGRAM:FUNC_ID",
        help=(
            "preserve an explicitly audited real child instead of replacing it; repeat for "
            "multiple children"
        ),
    )
    parser.add_argument(
        "--allow-inactive-compiled-children",
        action="store_true",
        help=(
            "add explicit fail-closed replacements for compiled children absent from all profile "
            "evidence; this remains non-strict and execution fails by timeout if reached"
        ),
    )
    parser.add_argument(
        "--declare-inactive-child",
        action="append",
        default=[],
        metavar="PROGRAM:FUNC_ID",
        help=(
            "diagnostically declare a compiled child unreachable; without a validated "
            "--inactive-reachability-report this remains non-strict"
        ),
    )
    parser.add_argument(
        "--inactive-reachability-report",
        type=Path,
        help=(
            "static generated-orchestration predicate proof; proven children become strict-safe "
            "declared-inactive replacements"
        ),
    )
    parser.add_argument(
        "--enable-feature-dispatch",
        action="store_true",
        help="enable registered-program feature variants for runtime dispatch",
    )
    parser.add_argument(
        "--allow-legacy-task-feature-model",
        action="store_true",
        help="allow a diagnostic non-strict plan from the deprecated task/feature model",
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--require-baseline-confidence",
        action="store_true",
        help="require every predicted task to use a measured-confidence point",
    )
    return parser.parse_args()


def _load_inactive_reachability_report(
    path: Path | None,
) -> tuple[set[tuple[str, int]], dict[str, Any] | None]:
    if path is None:
        return set(), None
    report = read_json(path)
    if report.get("schema_version") != 1:
        raise ContractError("inactive reachability report schema_version must be 1")
    if report.get("evidence_kind") != "generated_orchestration_static_predicate_proof":
        raise ContractError("inactive reachability report has unsupported evidence_kind")
    if report.get("capture_absence_used_as_proof") is not False:
        raise ContractError("inactive reachability report must not use capture absence as proof")
    for evidence_name in ("source_plan", "orchestration_source"):
        evidence = report.get(evidence_name)
        if not isinstance(evidence, dict) or not evidence.get("path") or not evidence.get("sha256"):
            raise ContractError(
                f"inactive reachability report is missing {evidence_name} identity"
            )
        evidence_path = Path(evidence["path"])
        if not evidence_path.is_file():
            raise ContractError(
                f"inactive reachability report {evidence_name} is unavailable: {evidence_path}"
            )
        actual_sha256 = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        if actual_sha256 != evidence["sha256"]:
            raise ContractError(
                f"inactive reachability report {evidence_name} SHA256 mismatch"
            )
    target = set(report.get("target_callable_ids", []))
    proven = set(report.get("proven_inactive_callable_ids", []))
    if (
        report.get("strict_ready") is not True
        or target != proven
        or report.get("unresolved_callable_ids")
        or report.get("reachable_callable_ids")
    ):
        raise ContractError("inactive reachability report is not strict-ready")
    children = _parse_child_refs(sorted(proven), "inactive reachability report")
    identity = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "orchestration_source": report.get("orchestration_source"),
        "contract": report.get("contract"),
        "evidence_kind": report["evidence_kind"],
    }
    return children, identity


def _parse_estimator_overrides(values: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        program, separator, estimator = str(value).partition("=")
        if not separator or not program or estimator not in ESTIMATORS:
            raise ContractError(
                "--program-duration-estimator must use PROGRAM=ESTIMATOR"
            )
        if program in overrides:
            raise ContractError(f"duplicate duration estimator override: {program}")
        overrides[program] = estimator
    return overrides


def _parse_kernel_estimator_overrides(values: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        kernel_name, separator, estimator = str(value).partition("=")
        if not separator or not kernel_name or estimator not in ESTIMATORS:
            raise ContractError(
                "--kernel-duration-estimator must use KERNEL_NAME=ESTIMATOR"
            )
        if kernel_name in overrides:
            raise ContractError(f"duplicate kernel duration estimator override: {kernel_name}")
        overrides[kernel_name] = estimator
    return overrides


def _parse_feature_estimator_overrides(
    values: list[str],
) -> dict[tuple[str, str, str], str]:
    overrides: dict[tuple[str, str, str], str] = {}
    for value in values:
        program, separator, expression = str(value).partition(":")
        if not separator or not program:
            raise ContractError(
                "--feature-duration-estimator must use PROGRAM:FEATURE=VALUE=ESTIMATOR"
            )
        parts = expression.split("=", 2)
        if len(parts) != 3 or parts[2] not in ESTIMATORS or not parts[0] or not parts[1]:
            raise ContractError(
                "--feature-duration-estimator must use PROGRAM:FEATURE=VALUE=ESTIMATOR"
            )
        key = (program, parts[0], parts[1])
        if key in overrides:
            raise ContractError(f"duplicate feature duration estimator override: {key}")
        overrides[key] = parts[2]
    return overrides


def _parse_child_refs(values: list[str], option: str) -> set[tuple[str, int]]:
    parsed: set[tuple[str, int]] = set()
    for value in values:
        program, separator, func_id = str(value).partition(":")
        if not separator or not program or not func_id:
            raise ContractError(f"{option} must use PROGRAM:FUNC_ID")
        try:
            parsed.add((program, int(func_id)))
        except ValueError as error:
            raise ContractError(f"{option} must use PROGRAM:FUNC_ID") from error
    return parsed


def _select_estimator(
    program: str,
    features: dict[str, Any],
    feature_overrides: dict[tuple[str, str, str], str],
    program_overrides: dict[str, str],
    default: str,
) -> str:
    matches = [
        estimator
        for (override_program, feature, value), estimator in feature_overrides.items()
        if override_program == program and str(features.get(feature)) == value
    ]
    if len(matches) > 1:
        raise ContractError(
            f"multiple feature duration estimators match {program}: {features}"
        )
    return matches[0] if matches else program_overrides.get(program, default)
def _model_groups(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("groups"), list):
        raise ContractError("invalid model manifest")
    groups = {}
    for group in manifest["groups"]:
        key = str(group.get("latency_group_key", ""))
        if not key or key in groups:
            raise ContractError("model groups require unique latency_group_key values")
        if not isinstance(group.get("points"), list) or not group["points"]:
            raise ContractError(f"model group {key} has no feature points")
        groups[key] = group
    return groups


def _kernel_model_groups(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if (
        manifest.get("schema_version") != 1
        or manifest.get("kind") != "pypto_kernel_latency_model"
        or manifest.get("performance_contract")
        != "duration_by_kernel_name_and_ordered_input_shapes"
        or not isinstance(manifest.get("groups"), list)
    ):
        raise ContractError("invalid kernel latency model manifest")
    groups = {}
    for group in manifest["groups"]:
        key = str(group.get("kernel_shape_key", ""))
        signature = group.get("signature")
        if (
            not isinstance(signature, dict)
            or set(signature) != {"kernel_name", "ordered_input_shapes"}
        ):
            raise ContractError(
                "kernel model signature must contain only kernel_name and ordered_input_shapes"
            )
        if any(str(field).startswith(("block_", "task_", "caller_")) for field in group):
            raise ContractError("kernel model contains forbidden non-shape duration fields")
        if not key or key in groups:
            raise ContractError("kernel model groups require unique kernel_shape_key values")
        groups[key] = group
    return groups


def _kernel_task_prediction(
    task: dict[str, Any],
    groups: dict[str, dict[str, Any]],
    estimator: str,
    kernel_estimator_overrides: dict[str, str] | None = None,
    model_manifest: dict[str, Any] | None = None,
    adapter: Any | None = None,
) -> tuple[dict[str, Any] | None, str, list[str]]:
    names_by_subslot = task.get("kernel_names_by_subslot", {})
    if not isinstance(names_by_subslot, dict):
        return None, "invalid_kernel_names_by_subslot", []
    kernel_estimator_overrides = kernel_estimator_overrides or {}
    subslots: dict[str, float] = {}
    keys: list[str] = []
    source_points: list[str] = []
    methods: set[str] = set()
    low_confidence = False
    for slot, func_id in zip(SLOT_ORDER, task.get("kernel_ids", [-1, -1, -1])):
        if int(func_id) < 0:
            continue
        kernel_name = str(names_by_subslot.get(slot, ""))
        if not kernel_name:
            return None, "missing_kernel_name", keys
        selected_estimator = kernel_estimator_overrides.get(kernel_name, estimator)
        key = kernel_shape_key(kernel_name, task)
        keys.append(key)
        signature = kernel_shape_signature(kernel_name, task)
        latency_context = None
        context_builder = (
            getattr(adapter, "kernel_latency_context", None)
            if adapter is not None
            else None
        )
        if callable(context_builder):
            try:
                latency_context = context_builder(
                    kernel_name, task.get("features", {})
                )
            except (KeyError, TypeError, ValueError, RuntimeError):
                return None, "kernel_latency_context_projection_failed", keys
            if latency_context is not None and (
                not isinstance(latency_context, dict) or not latency_context
            ):
                return None, "invalid_kernel_latency_context", keys
        try:
            if model_manifest is None and key in groups:
                exact_group = groups[key]
                duration_field = f"{selected_estimator}_duration_us"
                if duration_field not in exact_group:
                    raise KernelShapeResolutionError(
                        f"kernel model group does not contain {duration_field}"
                    )
                resolved = {
                    "method": "exact_kernel_shape",
                    "duration_us": float(exact_group[duration_field]),
                    "confidence": exact_group.get("confidence"),
                    "source_kernel_shape_keys": [key],
                }
            else:
                resolved = resolve_kernel_shape(
                    model_manifest or {"groups": list(groups.values())},
                    signature,
                    selected_estimator,
                    latency_context,
                )
        except KernelShapeResolutionError as error:
            if model_manifest is None and str(error) == "missing exact kernel shape":
                return None, "missing_kernel_shape", keys
            return None, f"kernel_shape_resolution_failed:{error}", keys
        subslots[slot] = float(resolved["duration_us"])
        low_confidence = low_confidence or resolved.get("confidence") != "measured"
        source_points.extend(resolved.get("source_kernel_shape_keys", []))
        methods.add(str(resolved.get("method", "")))
    if not subslots:
        return None, "no_active_kernel", keys
    if methods == {"exact_kernel_shape"}:
        prediction_kind = "exact_kernel_shape"
    elif methods.issubset(
        {"exact_kernel_shape", "exact_kernel_shape_and_latency_context"}
    ):
        prediction_kind = "exact_kernel_shape_and_latency_context"
    else:
        prediction_kind = "bounded_collinear_kernel_shape_interpolation"
    return {
        "duration_us": max(subslots.values()),
        "subslots": subslots,
        "low_confidence": low_confidence,
        "source_points": sorted(set(source_points)),
    }, prediction_kind, keys


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _weighted_value(points: list[dict[str, Any]], weights: list[float], field: str) -> float:
    return sum(float(point[field]) * weight for point, weight in zip(points, weights)) / sum(weights)


def _estimate(record: dict[str, Any], estimator: str) -> float:
    field = f"{estimator}_duration_us"
    if field not in record:
        raise ContractError(
            f"model point does not contain {field}; rebuild the latency model"
        )
    return float(record[field])


def _predict(
    group: dict[str, Any], features: dict[str, Any], estimator: str
) -> tuple[dict[str, Any] | None, str]:

    points = group["points"]
    if not points or any(set(point.get("features", {})) != set(features) for point in points):
        return None, "feature_schema_mismatch"
    feature_key = canonical_json(features)
    exact_matches = [
        point
        for point in points
        if canonical_json(point.get("features", {})) == feature_key
    ]
    if len(exact_matches) > 1:
        return None, "duplicate_exact_feature_point"
    if exact_matches:
        exact = exact_matches[0]
        return {
            "duration_us": _estimate(exact, estimator),
            "subslots": {
                slot: _estimate(model, estimator)
                for slot, model in exact.get("subslot_models", {}).items()
            },
            "low_confidence": exact.get("confidence") == "low_confidence",
            "source_points": [exact.get("latency_key")],
        }, "exact"

    numeric_names = group.get("interpolation_axes", [])
    if not isinstance(numeric_names, list) or not all(
        isinstance(name, str) and name in features and _numeric(features[name])
        for name in numeric_names
    ):
        return None, "invalid_interpolation_axes"
    if not numeric_names:
        return None, "interpolation_axes_not_declared"
    categorical_names = [name for name in features if name not in numeric_names]
    candidates = [
        point
        for point in points
        if all(point["features"].get(name) == features[name] for name in categorical_names)
        and all(_numeric(point["features"].get(name)) for name in numeric_names)
    ]
    if not candidates:
        return None, "categorical_feature_miss"

    signature = group.get("signature", {})
    if (
        len(points) == 1
        and len(candidates) == 1
        and signature.get("argument_signature")
        and signature.get("kernel_names")
    ):
        point = candidates[0]
        return {
            "duration_us": _estimate(point, estimator),
            "subslots": {
                slot: _estimate(model, estimator)
                for slot, model in point.get("subslot_models", {}).items()
            },
            "low_confidence": point.get("confidence") == "low_confidence",
            "source_points": [point.get("latency_key")],
        }, "exact_operator_input_reuse"

    brackets: dict[str, tuple[float, ...]] = {}
    for name in numeric_names:
        values = sorted({float(point["features"][name]) for point in candidates})
        requested = float(features[name])
        if requested in values:
            brackets[name] = (requested,)
            continue
        lower = [value for value in values if value < requested]
        upper = [value for value in values if value > requested]
        if not lower or not upper:
            return None, "extrapolation_rejected"
        brackets[name] = (max(lower), min(upper))

    if not numeric_names:
        return None, "no_numeric_interpolation_axis"
    if all(len(bounds) == 1 for bounds in brackets.values()):
        return None, "ambiguous_feature_point"

    coordinate_points: dict[tuple[float, ...], list[dict[str, Any]]] = defaultdict(list)
    for point in candidates:
        coordinate_points[
            tuple(float(point["features"][name]) for name in numeric_names)
        ].append(point)

    selected_points: list[dict[str, Any]] = []
    weights: list[float] = []
    for coordinate in itertools.product(*(brackets[name] for name in numeric_names)):
        matches = coordinate_points.get(tuple(coordinate), [])
        if not matches:
            return None, "incomplete_interpolation_cell"
        if len(matches) != 1:
            return None, "ambiguous_feature_point"
        weight = 1.0
        for name, value in zip(numeric_names, coordinate):
            bounds = brackets[name]
            if len(bounds) == 1:
                continue
            low, high = bounds
            fraction = (float(features[name]) - low) / (high - low)
            weight *= fraction if value == high else 1.0 - fraction
        selected_points.append(matches[0])
        weights.append(weight)
    if not math.isclose(sum(weights), 1.0):
        return None, "invalid_interpolation_weights"

    slot_schemas = {
        tuple(sorted(point.get("subslot_models", {})))
        for point in selected_points
    }
    if len(slot_schemas) != 1:
        return None, "inconsistent_subslot_schema"
    common_slots = set(selected_points[0].get("subslot_models", {}))
    return {
        "duration_us": sum(
            _estimate(point, estimator) * weight
            for point, weight in zip(selected_points, weights)
        ),
        "subslots": {
            slot: sum(
                _estimate(point["subslot_models"][slot], estimator) * weight
                for point, weight in zip(selected_points, weights)
            )
            for slot in sorted(common_slots)
        },
        "low_confidence": any(point.get("confidence") == "low_confidence" for point in selected_points),
        "source_points": [point.get("latency_key") for point in selected_points],
    }, "interpolated_complete_cell"


def _compiled_kernel_configs(profiles: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    configs: dict[str, dict[int, dict[str, Any]]] = {}
    for profile in profiles:
        source = profile.get("source", {})
        capture_dir = Path(str(source.get("capture_dir", "")))
        program = str(profile.get("metadata", {}).get("program", ""))
        if not program:
            program = str(profile.get("tasks", [{}])[0].get("program", ""))
        if not program or not capture_dir:
            continue
        candidates = [
            capture_dir.parent.parent.parent / "next_levels" / program / "kernel_config.py",
            capture_dir.parent.parent.parent.parent / "next_levels" / program / "kernel_config.py",
        ]
        config_path = next((path for path in candidates if path.is_file()), None)
        if config_path is None:
            continue
        spec = importlib.util.spec_from_file_location(
            f"_pypto_plan_kernel_config_{program}_{len(configs)}", config_path
        )
        if spec is None or spec.loader is None:
            raise ContractError(f"cannot load compiled kernel config: {config_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        entries = configs.setdefault(program, {})
        for kernel in getattr(module, "KERNELS", []):
            func_id = int(kernel["func_id"])
            core_type = str(kernel["core_type"])
            previous = entries.setdefault(func_id, {"core_type": core_type, "name": str(kernel.get("name", ""))})
            if previous["core_type"] != core_type:
                raise ContractError(f"compiled kernel config maps {program}:{func_id} to multiple core types")
    return configs


def _unmodeled_compiled_callable_ids(
    compiled_configs: dict[str, dict[int, dict[str, Any]]],
    kernel_models: list[dict[str, Any]],
    preserved_children: set[tuple[str, int]] | None = None,
) -> list[str]:
    modeled_ids = {(str(entry["program"]), int(entry["func_id"])) for entry in kernel_models}
    preserved = preserved_children or set()
    return sorted(
        f"{program}:{func_id}"
        for program, config_entries in compiled_configs.items()
        for func_id in config_entries
        if (program, int(func_id)) not in modeled_ids
        and (program, int(func_id)) not in preserved
    )


def _control_directives(
    task: dict[str, Any], token_id: int, adapter: Any | None = None
) -> list[dict[str, Any]]:
    if adapter is not None:
        builder = getattr(adapter, "simulation_control_directives", None)
        if callable(builder):
            directives = builder(task, token_id)
            if not isinstance(directives, list) or any(
                not isinstance(item, dict) for item in directives
            ):
                raise ContractError(
                    "model adapter simulation_control_directives must return a list of objects"
                )
            return directives
    directives = []
    for output in sampled_id_outputs(task):
        directive = {
            "output": output["name"],
            "strategy": "constant_token",
            "token_id": token_id,
            "semantic_columns": 1,
            "padding_value": 0,
        }
        if "arg_index" in output:
            directive["arg_index"] = int(output["arg_index"])
        directives.append(directive)
    return directives


def _candidate_chip_ranks(candidates: list[dict[str, Any]]) -> set[int]:
    return {
        int(candidate["chip_rank"])
        for candidate in candidates
        if candidate.get("chip_rank") is not None
    }


def _feature_variant(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    durations = [float(candidate["duration_us"]) for candidate in candidates]
    controls_by_value = {
        canonical_json(candidate["control_outputs"]): candidate["control_outputs"]
        for candidate in candidates
    }
    if len(controls_by_value) != 1:
        raise ContractError("conflicting control outputs within one feature variant")
    raw_shape_keys = [candidate.get("kernel_shape_key") for candidate in candidates]
    shape_keys = {str(key) for key in raw_shape_keys if key}
    if shape_keys and (
        len(shape_keys) != 1 or any(not key for key in raw_shape_keys)
    ):
        raise ContractError(
            "one exact feature variant must bind exactly one kernel shape key"
        )
    return {
        "features": dict(candidates[0].get("features", {})),
        "duration_us": float(statistics.median(durations)),
        **({"kernel_shape_key": next(iter(shape_keys))} if shape_keys else {}),
        "control_outputs": next(iter(controls_by_value.values())),
    }


def _select_kernel_candidates(
    candidates: list[dict[str, Any]], preferred_roles: set[str]
) -> tuple[list[dict[str, Any]], bool]:
    preferred = [
        candidate
        for candidate in candidates
        if candidate.get("capture_role") in preferred_roles
    ]
    return (preferred, True) if preferred else (candidates, False)


def _build_kernel_model(
    program: str,
    func_id: int,
    candidates: list[dict[str, Any]],
    *,
    input_candidate_count: int,
    used_preference: bool,
    chip_rank: int | None = None,
) -> dict[str, Any]:
    controls_by_value = {
        canonical_json(candidate["control_outputs"]): candidate["control_outputs"]
        for candidate in candidates
    }
    if len(controls_by_value) != 1:
        raise ContractError("conflicting control outputs")
    durations = [float(candidate["duration_us"]) for candidate in candidates]
    feature_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        feature_groups[canonical_json(candidate.get("features", {}))].append(candidate)
    feature_variants = [_feature_variant(feature_groups[key]) for key in sorted(feature_groups)]
    model = {
        "program": program,
        "func_id": func_id,
        "duration_us": float(statistics.median(durations)),
        "min_duration_us": min(durations),
        "max_duration_us": max(durations),
        "candidate_count": len(candidates),
        "input_candidate_count": input_candidate_count,
        "aggregation": (
            "median_preferred_capture_role" if used_preference else "median_same_callable_feature"
        ),
        "selected_capture_roles": sorted(
            {str(candidate.get("capture_role", "")) for candidate in candidates}
        ),
        "feature_variants": feature_variants,
        "task_ids": sorted({str(candidate["task_id"]) for candidate in candidates}),
        "task_names": sorted({str(candidate["task_name"]) for candidate in candidates}),
        "subslots": sorted(
            {str(candidate["subslot"]) for candidate in candidates}, key=SLOT_ORDER.index
        ),
        "control_outputs": (
            next(iter(controls_by_value.values()))
            if len(controls_by_value) == 1
            else []
        ),
    }
    if chip_rank is not None:
        model["chip_rank"] = chip_rank
    return model


def _build_rank_partitioned_kernel_model(
    program: str,
    func_id: int,
    candidates: list[dict[str, Any]],
    all_candidates: list[dict[str, Any]],
    chip_ranks: set[int],
    *,
    used_preference: bool,
    kernel_shape_mode: bool,
) -> dict[str, Any]:
    rank_models = [
        _build_kernel_model(
            program,
            func_id,
            [candidate for candidate in candidates if int(candidate["chip_rank"]) == rank],
            input_candidate_count=sum(
                int(candidate.get("chip_rank", -1)) == rank for candidate in all_candidates
            ),
            used_preference=used_preference,
            chip_rank=rank,
        )
        for rank in sorted(chip_ranks)
    ]
    if kernel_shape_mode:
        duration_signatures = {
            canonical_json(
                {
                    "duration_us": model["duration_us"],
                    "min_duration_us": model["min_duration_us"],
                    "max_duration_us": model["max_duration_us"],
                    "feature_variants": [
                        {
                            "features": variant["features"],
                            "duration_us": variant["duration_us"],
                            "kernel_shape_key": variant.get("kernel_shape_key"),
                        }
                        for variant in model["feature_variants"]
                    ],
                }
            )
            for model in rank_models
        }
        if len(duration_signatures) != 1:
            raise ContractError(
                "kernel-shape rank variants must share one scalar duration model across all ranks"
            )
    model_entry = dict(rank_models[0])
    model_entry.pop("chip_rank", None)
    model_entry["rank_variants"] = rank_models
    model_entry["candidate_count"] = len(candidates)
    model_entry["input_candidate_count"] = len(all_candidates)
    model_entry["task_ids"] = sorted(
        {str(candidate["task_id"]) for candidate in candidates}
    )
    model_entry["task_names"] = sorted(
        {str(candidate["task_name"]) for candidate in candidates}
    )
    return model_entry


def main() -> int:
    args = parse_args()
    if args.sampled_token_id < 0:
        print("error: --sampled-token-id must be non-negative", file=sys.stderr)
        return 2
    try:
        profiles = [read_json(path) for path in args.profile_manifest]
        adapter = load_bridge_module()
        model = read_json(args.model_manifest)
        for profile in profiles:
            validate_profile_manifest(profile)
        required_context_builder = getattr(
            adapter, "required_latency_context_kernels", None
        )
        if callable(required_context_builder) and model.get("kind") == "pypto_kernel_latency_model":
            required_context_kernels_raw = required_context_builder()
            if not isinstance(required_context_kernels_raw, list) or any(
                not isinstance(kernel_name, str) or not kernel_name
                for kernel_name in required_context_kernels_raw
            ):
                raise ContractError(
                    "adapter returned an invalid required latency-context kernel list"
                )
            required_context_kernels = set(required_context_kernels_raw)
            declared_context_kernels_raw = model.get(
                "required_latency_context_kernels"
            )
            if not isinstance(declared_context_kernels_raw, list) or any(
                not isinstance(kernel_name, str) or not kernel_name
                for kernel_name in declared_context_kernels_raw
            ):
                raise ContractError(
                    "kernel latency model has no valid latency-context declaration"
                )
            declared_context_kernels = set(declared_context_kernels_raw)
            missing_context_declarations = sorted(
                required_context_kernels - declared_context_kernels
            )
            if missing_context_declarations:
                raise ContractError(
                    "kernel latency model lacks required latency-context declarations: "
                    f"{missing_context_declarations}"
                )
        if any(profile["model"] != profiles[0]["model"] for profile in profiles[1:]):
            raise ContractError("profile manifests must describe the same model")
        kernel_shape_mode = model.get("kind") == "pypto_kernel_latency_model"
        if not kernel_shape_mode:
            if args.strict:
                raise ContractError(
                    "strict plans require a scalar kernel-name/ordered-input-shapes model"
                )
            if not args.allow_legacy_task_feature_model:
                raise ContractError(
                    "legacy task/feature models require --allow-legacy-task-feature-model "
                    "and remain diagnostic"
                )
        groups = (
            _kernel_model_groups(model)
            if kernel_shape_mode
            else _model_groups(model)
        )
        compiled_configs = _compiled_kernel_configs(profiles)
    except (OSError, ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        kernel_estimator_overrides = _parse_kernel_estimator_overrides(
            args.kernel_duration_estimator
        )
        feature_overrides = _parse_feature_estimator_overrides(
            args.feature_duration_estimator
        )
        duration_overrides = _parse_estimator_overrides(
            args.program_duration_estimator
        )
        if kernel_shape_mode and (feature_overrides or duration_overrides):
            raise ContractError(
                "kernel-shape duration estimator cannot depend on program or runtime features"
            )
        if not kernel_shape_mode and kernel_estimator_overrides:
            raise ContractError(
                "kernel duration estimator overrides require a kernel-shape model"
            )
        if kernel_estimator_overrides:
            unknown_kernel_overrides = sorted(
                set(kernel_estimator_overrides)
                - {str(group["signature"]["kernel_name"]) for group in groups.values()}
            )
            if unknown_kernel_overrides:
                raise ContractError(
                    "kernel estimator overrides are absent from the model: "
                    f"{unknown_kernel_overrides}"
                )
        preserved_children = _parse_child_refs(args.preserve_child, "--preserve-child")
        declared_inactive_children = _parse_child_refs(
            args.declare_inactive_child, "--declare-inactive-child"
        )
        verified_inactive_children, reachability_identity = (
            _load_inactive_reachability_report(args.inactive_reachability_report)
        )
        inactive_children = declared_inactive_children | verified_inactive_children
    except (OSError, ValueError, ContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    unverified_inactive_children = inactive_children - verified_inactive_children
    if preserved_children & inactive_children:
        print("error: a child cannot be both preserved and declared inactive", file=sys.stderr)
        return 2
    unknown_preserved = sorted(
        f"{program}:{func_id}"
        for program, func_id in preserved_children
        if func_id not in compiled_configs.get(program, {})
    )
    if unknown_preserved:
        print(
            f"error: --preserve-child is not present in compiled kernel configs: {unknown_preserved}",
            file=sys.stderr,
        )
        return 2

    unknown_inactive = sorted(
        f"{program}:{func_id}"
        for program, func_id in inactive_children
        if func_id not in compiled_configs.get(program, {})
    )
    if unknown_inactive:
        print(
            f"error: --declare-inactive-child is not present in compiled kernel configs: {unknown_inactive}",
            file=sys.stderr,
        )
        return 2

    plan_tasks = []
    kernel_candidates: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    missing: list[str] = []
    low_confidence: list[str] = []
    extrapolation_rejections: list[str] = []
    control_directive_count = 0
    runtime_unmapped: list[str] = []

    for profile in profiles:
        for task in profile["tasks"]:
            program = task.get("program", "default")
            task_ref = f"{program}:{task['task_id']}"
            intercept = should_intercept(task)
            active_child_refs = {
                (str(program), int(func_id))
                for func_id in task.get("kernel_ids", [-1, -1, -1])
                if int(func_id) >= 0
            }
            preserve_control_task = bool(active_child_refs) and active_child_refs.issubset(
                preserved_children
            )
            group_key = None if kernel_shape_mode else latency_group_key(task, profile["model"])
            group = groups.get(group_key) if intercept and not kernel_shape_mode else None
            task_kernel_keys: list[str] = []
            prediction = None
            prediction_kind = "preserved"
            action = "preserve"
            if intercept and preserve_control_task:
                prediction_kind = "native_control_primitive"
                if kernel_shape_mode:
                    prediction, resolved_kind, task_kernel_keys = _kernel_task_prediction(
                        task,
                        groups,
                        _select_estimator(
                            program,
                            task.get("features", {}),
                            feature_overrides,
                            duration_overrides,
                            args.duration_estimator,
                        ),
                        kernel_estimator_overrides,
                        model,
                        adapter,
                    )
                    if prediction is None:
                        missing.append(f"{task_ref}:{resolved_kind}")
                    else:
                        prediction_kind = (
                            f"native_control_primitive_{resolved_kind}"
                        )
            elif intercept and kernel_shape_mode:
                prediction, prediction_kind, task_kernel_keys = _kernel_task_prediction(
                    task,
                    groups,
                    _select_estimator(
                        program,
                        task.get("features", {}),
                        feature_overrides,
                        duration_overrides,
                        args.duration_estimator,
                    ),
                    kernel_estimator_overrides,
                    model,
                    adapter,
                )
                if prediction is None:
                    action = "missing_model"
                    missing.append(f"{task_ref}:{prediction_kind}")
                else:
                    action = "simulate"
                    if prediction["low_confidence"]:
                        low_confidence.append(task_ref)
            elif intercept and group is None:
                action = "missing_model"
                missing.append(task_ref)
            elif intercept:
                prediction, prediction_kind = _predict(
                    group,
                    task.get("features", {}),
                    _select_estimator(
                        program,
                        task.get("features", {}),
                        feature_overrides,
                        duration_overrides,
                        args.duration_estimator,
                    ),
                )
                if prediction is None:
                    action = "missing_model"
                    missing.append(task_ref)
                    if prediction_kind == "extrapolation_rejected":
                        extrapolation_rejections.append(task_ref)
                else:
                    action = "simulate"
                    if prediction["low_confidence"]:
                        low_confidence.append(task_ref)

            directives = _control_directives(task, args.sampled_token_id, adapter)
            control_directive_count += len(directives)
            predicted = None if prediction is None else float(prediction["duration_us"])
            predicted_subslots = {} if prediction is None else prediction["subslots"]
            if action == "simulate":
                mapped = False
                for slot, func_id in zip(SLOT_ORDER, task.get("kernel_ids", [-1, -1, -1])):
                    if int(func_id) < 0:
                        continue
                    if (str(program), int(func_id)) in preserved_children:
                        mapped = True
                        continue
                    mapped = True
                    controls = [directive for directive in directives if "arg_index" in directive]
                    kernel_candidates[(program, int(func_id))].append(
                        {
                            "task_id": task["task_id"],
                            "task_name": task["task_name"],
                            "subslot": slot,
                            "duration_us": float(predicted_subslots.get(slot, predicted)),
                            "capture_role": str(
                                task.get("features", {}).get("capture_role", "")
                            ),
                            "features": dict(task.get("features", {})),
                            "kernel_shape_key": (
                                task_kernel_keys[
                                    [
                                        active_slot
                                        for active_slot, active_func_id in zip(
                                            SLOT_ORDER,
                                            task.get("kernel_ids", [-1, -1, -1]),
                                        )
                                        if int(active_func_id) >= 0
                                    ].index(slot)
                                ]
                                if kernel_shape_mode
                                and len(task_kernel_keys) == len(task.get("active_subslots", []))
                                else None
                            ),
                            "chip_rank": task.get("metadata", {}).get(
                                "chip_rank", profile.get("source", {}).get("chip_rank")
                            ),
                            "control_outputs": controls,
                        }
                    )
                if not mapped:
                    runtime_unmapped.append(task_ref)

            plan_tasks.append(
                {
                    "task_id": task["task_id"],
                    "task_name": task["task_name"],
                    "program": program,
                    "features": dict(task.get("features", {})),
                    "chip_rank": task.get("metadata", {}).get(
                        "chip_rank", profile.get("source", {}).get("chip_rank")
                    ),
                    "action": action,
                    "latency_key": (
                        None
                        if kernel_shape_mode or not intercept
                        else latency_key(task, profile["model"])
                    ),
                    "latency_group_key": group_key if intercept else None,
                    "kernel_shape_keys": task_kernel_keys,
                    "prediction_kind": prediction_kind,
                    "prediction_source_points": [] if prediction is None else prediction["source_points"],
                    "predicted_duration_us": predicted,
                    "predicted_subslot_durations_us": predicted_subslots,
                    "control_outputs": directives,
                }
            )

    kernel_models: list[dict[str, Any]] = []
    synthetic_callable_ids: list[str] = []
    unmodeled_compiled_callable_ids: list[str] = []
    runtime_conflicts: list[str] = []
    preferred_roles = set(args.prefer_capture_role)
    preferred_candidate_count = 0
    for (program, func_id), all_candidates in sorted(kernel_candidates.items()):
        candidates, used_preference = _select_kernel_candidates(
            all_candidates, preferred_roles
        )
        if used_preference:
            preferred_candidate_count += len(candidates)
        chip_ranks = _candidate_chip_ranks(candidates)
        kernel_shape_keys = {
            str(candidate.get("kernel_shape_key"))
            for candidate in candidates
            if candidate.get("kernel_shape_key")
        }
        if kernel_shape_mode and not kernel_shape_keys:
            runtime_conflicts.append(f"{program}:{func_id}:missing_kernel_shape_key")
            continue
        world_sizes = {
            int(candidate.get("features", {}).get("tp_world_size", 1))
            for candidate in candidates
        }
        if len(world_sizes) != 1:
            runtime_conflicts.append(f"{program}:{func_id}:world_size:{sorted(world_sizes)}")
            continue
        world_size = next(iter(world_sizes))
        expected_ranks = set(range(world_size)) if world_size > 1 else chip_ranks
        if world_size > 1 and chip_ranks != expected_ranks:
            runtime_conflicts.append(
                f"{program}:{func_id}:rank_coverage:{sorted(chip_ranks)}!={sorted(expected_ranks)}"
            )
            continue
        excluded_roles = sorted(
            {str(candidate.get("capture_role", "")) for candidate in all_candidates}
            - {str(candidate.get("capture_role", "")) for candidate in candidates}
        )
        try:
            if len(chip_ranks) > 1:
                model_entry = _build_rank_partitioned_kernel_model(
                    program,
                    func_id,
                    candidates,
                    all_candidates,
                    chip_ranks,
                    used_preference=used_preference,
                    kernel_shape_mode=kernel_shape_mode,
                )
            else:
                only_rank = (
                    None
                    if kernel_shape_mode
                    else next(iter(chip_ranks)) if chip_ranks else None
                )
                model_entry = _build_kernel_model(
                    program,
                    func_id,
                    candidates,
                    input_candidate_count=len(all_candidates),
                    used_preference=used_preference,
                    chip_rank=only_rank,
                )
            model_entry["excluded_capture_roles"] = excluded_roles
            if kernel_shape_mode:
                if len(kernel_shape_keys) == 1:
                    model_entry["kernel_shape_key"] = next(iter(kernel_shape_keys))
                model_entry["kernel_shape_keys"] = sorted(kernel_shape_keys)
                model_entry["performance_contract"] = (
                    "duration_by_kernel_name_and_ordered_input_shapes"
                )
            kernel_models.append(model_entry)
        except ContractError:
            runtime_conflicts.append(f"{program}:{func_id}:control_outputs")
            continue

    inactive_compiled_callable_ids: list[str] = []
    if args.replace_unmodeled_children or args.allow_inactive_compiled_children or inactive_children:
        modeled_ids = {(str(entry["program"]), int(entry["func_id"])) for entry in kernel_models}
        for program, config_entries in sorted(compiled_configs.items()):
            for func_id, config in sorted(config_entries.items()):
                if (program, func_id) in modeled_ids or (program, func_id) in preserved_children:
                    continue
                slot = "AIC" if config["core_type"] == "aic" else "AIV0"
                fail_closed = bool(args.allow_inactive_compiled_children)
                declared_inactive = (program, func_id) in inactive_children
                static_reachability_proven = (
                    program, func_id
                ) in verified_inactive_children
                if not fail_closed and not declared_inactive and not args.replace_unmodeled_children:
                    continue
                fail_closed = fail_closed or declared_inactive
                kernel_models.append(
                    {
                        "program": program,
                        "func_id": func_id,
                        "duration_us": 0.0,
                        "min_duration_us": 0.0,
                        "max_duration_us": 0.0,
                        "candidate_count": 0,
                        "input_candidate_count": 0,
                        "aggregation": (
                            "fail_closed_inactive_compiled_child"
                            if fail_closed and not declared_inactive
                            else "declared_inactive_compiled_child"
                            if declared_inactive
                            else "synthetic_zero_unmodeled_child"
                        ),
                        "selected_capture_roles": [],
                        "excluded_capture_roles": [],
                        "feature_variants": [],
                        "task_ids": [],
                        "task_names": [config["name"]],
                        "subslots": [slot],
                        "control_outputs": [],
                        "replacement_required": True,
                        "synthetic_zero": not fail_closed,
                        "fail_closed": fail_closed,
                        "declared_inactive": declared_inactive,
                        "static_reachability_proven": static_reachability_proven,
                    }
                )
                if fail_closed and not declared_inactive:
                    unmodeled_compiled_callable_ids.append(f"{program}:{func_id}")
                elif declared_inactive:
                    inactive_compiled_callable_ids.append(f"{program}:{func_id}")
                else:
                    synthetic_callable_ids.append(f"{program}:{func_id}")
        kernel_models.sort(key=lambda entry: (str(entry["program"]), int(entry["func_id"])))

    unmodeled_compiled_callable_ids = _unmodeled_compiled_callable_ids(
        compiled_configs, kernel_models, preserved_children
    )

    unresolved_feature_variants = [] if args.enable_feature_dispatch else [
        f"{entry['program']}:{entry['func_id']}"
        for entry in kernel_models
        if len(entry.get("feature_variants", [])) > 1
    ]
    invalid_feature_dispatch = []
    if args.enable_feature_dispatch:
        adapter_validator = (
            getattr(adapter, "validate_simulation_feature_variant", None)
            if adapter is not None
            else None
        )
        for entry in kernel_models:
            program = str(entry["program"])
            feature_sources = [entry, *entry.get("rank_variants", [])]
            for source in feature_sources:
                for variant in source.get("feature_variants", []):
                    features = variant.get("features", {})
                    if callable(adapter_validator):
                        if adapter_validator(program, features) is not None:
                            invalid_feature_dispatch.append(f"{program}:{entry['func_id']}")
                        continue
                    required = {"active_batch"}
                    if program == "prefill_fwd":
                        required.add("active_tokens")
                    elif program == "decode_fwd":
                        required.update(("active_tokens", "kv_length"))
                    if not required.issubset(features):
                        invalid_feature_dispatch.append(f"{program}:{entry['func_id']}")

    fail_closed_callable_ids = sorted(
        f"{entry['program']}:{entry['func_id']}"
        for entry in kernel_models
        if entry.get("fail_closed") and not entry.get("declared_inactive")
    )
    strict_ready = (
        kernel_shape_mode
        and not missing
        and not runtime_conflicts
        and (args.enable_feature_dispatch or not unresolved_feature_variants)
        and not invalid_feature_dispatch
        and not fail_closed_callable_ids
        and not synthetic_callable_ids
        and not unmodeled_compiled_callable_ids
        and not unverified_inactive_children
        and (
            not (args.require_baseline_confidence or args.strict)
            or not low_confidence
        )
    )
    runtime_stub_ready = (
        (strict_ready or bool(synthetic_callable_ids) or bool(fail_closed_callable_ids))
        and not unmodeled_compiled_callable_ids
        and (args.enable_feature_dispatch or not unresolved_feature_variants)
        and not invalid_feature_dispatch
        and not runtime_unmapped
        and all(
            not task["control_outputs"]
            or all("arg_index" in item for item in task["control_outputs"])
            for task in plan_tasks
            if task["action"] == "simulate"
        )
    )
    coverage = {
        "schema_version": 1,
        "task_count": len(plan_tasks),
        "simulated_task_count": sum(task["action"] == "simulate" for task in plan_tasks),
        "preserved_task_count": sum(task["action"] == "preserve" for task in plan_tasks),
        "missing_model_task_ids": missing,
        "low_confidence_task_ids": low_confidence,
        "extrapolation_rejected_task_ids": extrapolation_rejections,
        "runtime_unmapped_task_ids": runtime_unmapped,
        "runtime_callable_conflicts": runtime_conflicts,
        "unresolved_feature_variants": sorted(unresolved_feature_variants),
        "invalid_feature_dispatch": sorted(set(invalid_feature_dispatch)),
        "runtime_callable_count": len(kernel_models),
        "synthetic_callable_ids": sorted(synthetic_callable_ids),
        "fail_closed_callable_ids": fail_closed_callable_ids,
        "inactive_compiled_callable_ids": sorted(inactive_compiled_callable_ids),
        "verified_inactive_callable_ids": sorted(
            f"{program}:{func_id}"
            for program, func_id in verified_inactive_children
        ),
        "unverified_inactive_callable_ids": sorted(
            f"{program}:{func_id}"
            for program, func_id in unverified_inactive_children
        ),
        "inactive_reachability_evidence": reachability_identity,
        "preserved_compiled_callable_ids": sorted(
            f"{program}:{func_id}" for program, func_id in preserved_children
        ),
        "unmodeled_compiled_callable_ids": unmodeled_compiled_callable_ids,
        "collapsed_kernel_candidate_count": sum(len(values) for values in kernel_candidates.values()),
        "preferred_kernel_candidate_count": preferred_candidate_count,
        "control_directive_count": control_directive_count,
        "strict_ready": strict_ready,
        "runtime_stub_ready": runtime_stub_ready,
        "npu_accessed": False,
        "performance_model": (
            "kernel_shape_only" if kernel_shape_mode else "legacy_task_feature"
        ),
        "source_model_manifest": str(args.model_manifest.resolve()),
        "replacement_policy": (
            "all_compiled_children_fail_closed"
            if args.allow_inactive_compiled_children
            else "all_compiled_children"
            if args.replace_unmodeled_children
            else "profile_modeled_children"
        ),
        "feature_dispatch": (
            "registered_program_variant_clone_v1" if args.enable_feature_dispatch else None
        ),
    }
    plan = {
        "schema_version": 1,
        "producer": "pypto-emulate",
        "execution_mode": "sleep",
        "backend": args.backend,
        "interception_layer": "a2a3_device_child_dispatch",
        "model": profiles[0]["model"],
        "performance_model": (
            "kernel_shape_only" if kernel_shape_mode else "legacy_task_feature"
        ),
        "source_model_manifest": str(args.model_manifest.resolve()),
        "source_profile_manifests": [str(path.resolve()) for path in args.profile_manifest],
        "sampled_token_id": args.sampled_token_id,
        "preferred_capture_roles": sorted(preferred_roles),
        "duration_estimator": args.duration_estimator,
        "kernel_duration_estimators": kernel_estimator_overrides,
        "program_duration_estimators": duration_overrides,
        "feature_duration_estimators": {
            f"{program}:{feature}={value}": estimator
            for (program, feature, value), estimator in feature_overrides.items()
        },
        "tasks": plan_tasks,
        "kernel_models": kernel_models,
        "inactive_reachability_evidence": reachability_identity,
        "coverage": coverage,
    }
    write_json(args.output / "simulation_plan.json", plan)
    write_json(args.output / "coverage.json", coverage)
    if args.strict and not strict_ready:
        print("error: simulation plan is not strict-ready", file=sys.stderr)
        return 3
    print(args.output / "simulation_plan.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
