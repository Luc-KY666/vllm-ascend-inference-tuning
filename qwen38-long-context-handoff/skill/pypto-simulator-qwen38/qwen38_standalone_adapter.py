"""Standalone adapter for co-agent-serving/Qwen3.8-27B.

The generic hooks load this module through PYPTO_MODEL_ADAPTER_PATH. Model
imports stay here so profile/sleep/timewarp infrastructure does not branch on a
model name.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_ARTIFACT_MATERIALIZE_LOCK = threading.Lock()
_PROFILE_INSTALLED = False
_PROGRAM_NAMES: dict[int, str] = {}

_MEMORY_RUNTIME_IDENTITY = {
    "serving_commit": "34add348af63e2b6288557b3d5c1f7ae6bc145af",
    "pypto_commit": "98752784548b777b2377a9084411c3716eb341d6",
    "simpler_commit": "c1f89ea431f5306f78c0e4ab9573c829756d7f1e",
    "ptoas_version": "0.65",
    "resource_policy_version": "teacher-safe-gather-tail-packet-source2",
    "weight_abi": "TP_BANK_SPECS",
    "resident_abi": "TensorParallelRunner.state_specs",
}
_STATE_ALLOCATION_PHASES = (
    "conv_state_materialize",
    "recurrent_state_materialize",
    "kv_key_pool_materialize",
    "kv_value_pool_materialize",
    "prefix_conv_mirror",
    "prefix_recurrent_mirror",
)
_STATE_DOMAIN_BYTES_ACROSS_RANKS = {
    "conv_state": 125829120,
    "recurrent_state": 4831838208,
    "kv_key_pool": 10267656192,
    "kv_value_pool": 10267656192,
    "prefix_conv_mirrors": 503316480,
    "prefix_recurrent_mirrors": 19327352832,
    "resident_state_and_kv_total": 45323649024,
}


def _validate_memory_profile_identity(profile: Any) -> None:
    identity = getattr(profile, "runtime_identity", None)
    domains = getattr(profile, "allocation_domains", None)
    if not isinstance(identity, dict) or not isinstance(domains, dict):
        raise RuntimeError("Qwen3.8 memory profile lacks runtime identity or allocation domains")
    mismatches = {
        key: (identity.get(key), expected)
        for key, expected in _MEMORY_RUNTIME_IDENTITY.items()
        if identity.get(key) != expected
    }
    logical = domains.get("logical_extent_bytes_across_ranks")
    if not isinstance(logical, dict):
        raise RuntimeError("Qwen3.8 memory profile lacks rank-aggregate logical domains")
    for key, expected in _STATE_DOMAIN_BYTES_ACROSS_RANKS.items():
        if logical.get(key) != expected:
            mismatches[f"allocation_domains.{key}"] = (logical.get(key), expected)
    policy = domains.get("runtime_policy_bytes_per_rank")
    required_policy_fields = {
        "ring_heaps",
        "communication_live",
        "dynamic_scratch",
        "host_argument_staging",
        "reset_staging_reserve",
        "native_future_margin",
        "future_bytes_after_prepare",
    }
    if not isinstance(policy, dict) or set(policy) != required_policy_fields:
        mismatches["runtime_policy.fields"] = (
            None if not isinstance(policy, dict) else sorted(policy),
            sorted(required_policy_fields),
        )
    elif (
        not isinstance(policy["ring_heaps"], list)
        or len(policy["ring_heaps"]) != 4
        or any(type(value) is not int or value <= 0 for value in policy["ring_heaps"])
        or any(
            type(policy[field]) is not int or policy[field] < 0
            for field in required_policy_fields - {"ring_heaps"}
        )
    ):
        mismatches["runtime_policy.values"] = (policy, "non-negative exact byte counts")
    if mismatches:
        raise RuntimeError(f"Qwen3.8 memory profile identity mismatch: {mismatches}")


def _support_domain() -> dict[str, Any]:
    profile = os.environ.get("PYPTO_QWEN38_SUPPORT_PROFILE", "").strip()
    if profile == "b2-prompt8-output2-threshold32":
        return {
            "tp": 2,
            "dp": 1,
            "ep": 1,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "prompt_tokens": 8,
            "output_tokens": 2,
            "effective_batch": 2,
            "actual_rows_prefill": 16,
            "actual_rows_decode": 2,
            "allocated_rows_prefill": 16,
            "allocated_rows_decode": 16,
            "max_model_len": 512,
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 16,
            "long_prefill_token_threshold": 32,
            "request_concurrency": 2,
            "traffic": "synchronized_waves",
            "lookup": "exact_only",
        }
    if profile == "batch16-prompt8-output2":
        return {
            "tp": 2,
            "dp": 1,
            "ep": 1,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "prompt_tokens": 8,
            "output_tokens": 2,
            "effective_batch": 16,
            "actual_rows_prefill": 128,
            "actual_rows_decode": 16,
            "allocated_rows_prefill": 128,
            "allocated_rows_decode": 16,
            "max_model_len": 512,
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 16,
            "request_concurrency": 16,
            "traffic": "synchronized_waves",
            "lookup": "exact_only",
        }
    return {
        "tp": 2,
        "dp": 1,
        "ep": 1,
        "mtp_tokens": 0,
        "prefix_cache": False,
        "sampling": "greedy",
        "actual_rows": 1,
        "allocated_rows": 16,
        "prompt_tokens": 1,
        "output_tokens": 2,
        "max_num_seqs": 1,
        "traffic": "serial",
        "lookup": "exact_only",
    }


def simulation_metadata() -> dict[str, Any]:
    """Describe this standalone stack to the generic automation workflow."""
    return {
        "schema_version": 1,
        "model": {"family": "qwen3.8", "model_id": "qwen3.8-27b-tp2"},
        "programs": {
            "target": {
                "placement": "all_ranks",
                "ranks": [0, 1],
                "phases": ["prefill", "decode", "mixed"],
                "profile_policy": "one_target_ordinal_per_process",
            },
            "zero": {
                "placement": "all_ranks",
                "ranks": [0, 1],
                "phases": ["request_initialization"],
            },
            "restore": {"support": "fail_closed_until_profiled"},
            "copy_pages": {"support": "fail_closed_until_profiled"},
            "resident_gather": {"support": "fail_closed_until_profiled"},
            "resident_tail_update": {"support": "fail_closed_until_profiled"},
            "prefix_restore": {"support": "fail_closed_until_profiled"},
            "draft": {"support": "fail_closed_until_mtp3_profiled"},
        },
        "support_domain": _support_domain(),
        "profile_matrix": {
            "prefill_prompt_tokens": [1, 8, 32, 128, 512, 2048, 4096],
            "decode_positions": [1, 8, 32, 128, 512, 2048, 4096, 8192],
            "effective_batch": [1, 2, 4, 8, 16],
            "minimum_independent_workloads": 3,
            "static_reachability_per_shape": True,
        },
        "metrics": {
            "protocol": "openai_completions_response_metrics_v1",
            "endpoint": "/v1/completions",
            "fields_ms": ["ttft_ms", "tpot_ms"],
            "derived_e2el": "ttft_ms + tpot_ms * (output_tokens - 1)",
            "token_ids": "choices[0].token_ids",
            "server_metrics_endpoint": "/metrics",
        },
    }


def validate_request_payload(
    payload: dict[str, Any], support_domain: dict[str, Any] | None = None
) -> str | None:
    """Reject HTTP requests outside the currently accepted exact support cell."""
    if not isinstance(payload, dict):
        return "payload must be an object"
    if payload.get("model", "qwen3.8-27B") != "qwen3.8-27B":
        return "model must be qwen3.8-27B"
    domain = support_domain if isinstance(support_domain, dict) else _support_domain()
    prompt_tokens = domain.get("prompt_tokens")
    prompt = payload.get("prompt")
    if type(prompt_tokens) is not int or prompt_tokens < 1:
        return "support domain has no valid prompt_tokens coordinate"
    if isinstance(prompt, list):
        if len(prompt) != prompt_tokens or any(type(token) is not int for token in prompt):
            return f"exact cell requires a {prompt_tokens}-token integer prompt"
    elif prompt_tokens == 1 and prompt == "Hello":
        pass
    else:
        return f"exact cell requires a {prompt_tokens}-token integer prompt"
    if payload.get("max_tokens") != 2 and payload.get("max_completion_tokens") != 2:
        return "max_tokens must be exactly 2"
    if float(payload.get("temperature", 0.0)) != 0.0:
        return "temperature must be 0"
    if float(payload.get("top_p", 1.0)) != 1.0 or payload.get("top_k") is not None:
        return "only greedy top_p=1 with no top_k is accepted"
    if payload.get("ignore_eos") is not True:
        return "ignore_eos must be true for the fixed two-token contract"
    if payload.get("stream", False) is not False:
        return "streaming requests are not in the accepted cell"
    if payload.get("stop") is not None:
        return "stop strings are not in the accepted cell"
    unsupported = {"seed", "logprobs"} & {
        key for key, value in payload.items() if value is not None
    }
    if unsupported:
        return f"unsupported request controls: {sorted(unsupported)}"
    return None


def extract_request_metrics(
    response: dict[str, Any], *, wall_duration_ms: float
) -> dict[str, Any]:
    """Normalize exact scheduler token-boundary metrics from one HTTP response."""
    timing = response.get("metrics")
    usage = response.get("usage")
    choices = response.get("choices")
    if not isinstance(timing, dict) or not isinstance(usage, dict):
        raise RuntimeError("Qwen3.8 response lacks timing or usage metrics")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise RuntimeError("Qwen3.8 response must contain exactly one choice")
    output_tokens = usage.get("completion_tokens")
    ttft_ms = timing.get("ttft_ms")
    tpot_ms = timing.get("tpot_ms")
    if type(output_tokens) is not int or output_tokens < 2:
        raise RuntimeError("Qwen3.8 TPOT/E2EL contract requires at least two output tokens")
    if not isinstance(ttft_ms, (int, float)) or not math.isfinite(float(ttft_ms)):
        raise RuntimeError("Qwen3.8 response has invalid TTFT")
    if not isinstance(tpot_ms, (int, float)) or not math.isfinite(float(tpot_ms)):
        raise RuntimeError("Qwen3.8 response has invalid TPOT")
    token_ids = choices[0].get("token_ids")
    if not isinstance(token_ids, list) or len(token_ids) != output_tokens:
        raise RuntimeError("Qwen3.8 response token count does not match usage")
    if any(type(token) is not int for token in token_ids):
        raise RuntimeError("Qwen3.8 response contains a non-integer token ID")
    finish_reason = choices[0].get("finish_reason")
    if not isinstance(finish_reason, str) or not finish_reason:
        raise RuntimeError("Qwen3.8 response lacks finish reason")
    e2el_ms = float(ttft_ms) + float(tpot_ms) * (output_tokens - 1)
    return {
        "ttft_ms": float(ttft_ms),
        "tpot_ms": float(tpot_ms),
        "e2el_ms": e2el_ms,
        "output_tokens": output_tokens,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "token_ids": [int(token) for token in token_ids],
        "finish_reason": finish_reason,
        "client_wall_ms": float(wall_duration_ms),
        "e2el_boundary": "request_submitted_to_last_token",
    }


def _append_json(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    with _LOCK, path.open("a", encoding="ascii") as stream:
        stream.write(line)


def _label_program(program: Any, name: str) -> None:
    _PROGRAM_NAMES[id(program)] = name
    setattr(program, "_pypto_simulator_program_name", name)
    output_dir = Path(program.output_dir).resolve()
    if any((directory / "artifact_manifest.json").is_file() for directory in (output_dir, *output_dir.parents)):
        return
    sidecar = {"schema_version": 1, "program": name, "output_dir": str(output_dir)}
    for directory in (output_dir, *output_dir.glob("next_levels/*")):
        if directory.is_dir():
            (directory / "dispatch_program.json").write_text(
                json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="ascii"
            )


def _label_runner_programs(runner: Any) -> None:
    for name, program in runner.programs.items():
        _label_program(program, str(name))
    for attribute, name in (("restore", "restore"), ("zero", "zero"), ("copy_pages", "copy_pages")):
        _label_program(getattr(runner, attribute), name)


def _program_name(program: Any) -> str:
    value = getattr(program, "_pypto_simulator_program_name", None)
    if value:
        return str(value)
    value = _PROGRAM_NAMES.get(id(program))
    if value:
        return value
    output_dir = Path(program.output_dir)
    for directory in (output_dir, *output_dir.glob("next_levels/*")):
        sidecar = directory / "dispatch_program.json"
        if sidecar.is_file():
            return str(json.loads(sidecar.read_text(encoding="ascii"))["program"])
    raise RuntimeError(f"unlabeled standalone compiled program: {output_dir}")


def _child_program_names(program: Any) -> list[str]:
    next_levels = Path(program.output_dir) / "next_levels"
    names = [
        path.name
        for path in next_levels.glob("*")
        if path.is_dir() and (path / "kernel_config.py").is_file()
    ]
    if not names:
        raise RuntimeError(f"standalone compiled program has no child programs: {program.output_dir}")
    return sorted(names)


def _batch_shape_signature(
    runner: Any, slots: Any, sequences: Any, positions: Any
) -> list[dict[str, Any]]:
    if len(slots) != len(sequences) or len(slots) != len(positions):
        raise ValueError("batch shape metadata length mismatch")
    signature = []
    requests = getattr(runner, "requests", {})
    for index, (slot, sequence, position) in enumerate(
        zip(slots, sequences, positions, strict=True)
    ):
        request = slot.request
        runtime = requests.get(getattr(request, "request_id", ""), {})
        temperature = float(request.sampling.temperature)
        signature.append(
            {
                "slot_index": index,
                "phase": str(slot.phase),
                "token_count": len(sequence),
                "position": int(position),
                "end_position": int(position) + len(sequence),
                "completes_prefill": bool(getattr(slot, "completes_prefill", False)),
                "sampling": "greedy" if temperature == 0.0 else "stochastic",
                "state_slot": int(runtime["slot"]) if "slot" in runtime else None,
            }
        )
    return signature


def _model_features(runner: Any, kind: str, slots: Any, sequences: Any, positions: Any) -> dict[str, Any]:
    counts = [len(value) for value in sequences]
    actual_rows = sum(counts)
    batch = runner._bucket(len(slots))
    rows = next((value for value in runner._row_buckets(batch) if value >= actual_rows), None)
    if rows is None:
        raise RuntimeError("standalone profile cannot derive allocated rows")
    phases = {str(slot.phase) for slot in slots if len(slot.token_ids)}
    phase = next(iter(phases)) if len(phases) == 1 else "mixed"
    sampling_modes = {
        "greedy" if float(slot.request.sampling.temperature) == 0.0 else "stochastic"
        for slot in slots
    }
    sampling = next(iter(sampling_modes)) if len(sampling_modes) == 1 else "mixed"
    features = {
        "program": kind,
        "tp_world_size": 2,
        "mtp_tokens": int(runner.settings.speculative_tokens),
        "prefix_cache": bool(runner.settings.prefix_cache),
        "sampling": sampling,
        "phase": phase,
        "request_bucket": int(batch),
        "effective_batch": sum(value > 0 for value in counts),
        "actual_rows": int(actual_rows),
        "allocated_rows": int(rows),
        "max_request_tokens": max(counts, default=0),
        "max_position": max((position + count for position, count in zip(positions, counts, strict=True)), default=0),
        "decision_rows": max(16, 4 * batch),
    }
    identity_version = os.environ.get("PYPTO_QWEN38_BATCH_SHAPE_IDENTITY", "").strip()
    if identity_version:
        if identity_version != "v2":
            raise RuntimeError(
                "PYPTO_QWEN38_BATCH_SHAPE_IDENTITY must be empty or 'v2'"
            )
        features["batch_shape_schema"] = 2
        features["prefill_chunk_limit"] = int(
            runner.chunk_threshold or runner.settings.max_model_len
        )
        features["slot_signature"] = _batch_shape_signature(
            runner, slots, sequences, positions
        )
    return features


def _aux_features(program: str) -> dict[str, Any]:
    return {
        "program": program,
        "tp_world_size": 2,
        "mtp_tokens": int(os.environ.get("NUM_SPECULATIVE_TOKENS", "0")),
        "prefix_cache": os.environ.get("PREFIX_CACHE", "0") == "1",
    }


def _capture_dirs(program: Any) -> set[Path]:
    output = Path(program.output_dir)
    return {
        path.resolve()
        for path in output.rglob("d*")
        if path.is_dir() and path.parent.name.startswith("rank") and path.parent.parent.name == "dfx_outputs"
    }


def _write_capture_identity(
    directories: set[Path], program: str, ordinal: int, features: dict[str, Any], output_dir: Path
) -> None:
    for directory in sorted(directories):
        rank_name = directory.parent.name
        rank = int(rank_name.removeprefix("rank"))
        payload = {
            "schema_version": 1,
            "program": program,
            "dispatch_ordinal": ordinal,
            "chip_rank": rank,
            "features": features,
            "compiled_output_dir": str(output_dir.resolve()),
        }
        (directory / "dispatch_identity.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii"
        )


def virtual_memory_operation_groups() -> dict[str, list[str]]:
    return {
        "weight_materialize": ["weight_materialize"],
        "kv_materialize": list(_STATE_ALLOCATION_PHASES),
    }


def required_virtual_memory_operations() -> list[str]:
    # Resident KV/recurrent state is part of the exact startup state extent.
    # Dynamic control scratch stays physically writable for control ABI output.
    return []


_PAGED_ATTENTION_KERNELS = {
    "qwen_paged_attention_aic",
    "qwen_paged_attention_aiv",
}
_TP_CONTROL_KERNELS = {
    "tp_clear_credits",
    "tp_publish",
    "tp_publish_0",
    "tp_ready",
    "tp_ready_0",
    "tp_reduce",
    "tp_reduce_0",
    "tp_release",
    "tp_release_0",
    "tp_reuse",
    "tp_reuse_0",
    "tp_wait",
    "tp_wait_0",
}


def required_latency_context_kernels() -> list[str]:
    return sorted(_PAGED_ATTENTION_KERNELS | _TP_CONTROL_KERNELS)


def kernel_latency_context(
    kernel_name: str, runtime_features: dict[str, Any]
) -> dict[str, Any] | None:
    """Return exact value-dependent work coordinates for attention and TP control."""
    if kernel_name not in _PAGED_ATTENTION_KERNELS | _TP_CONTROL_KERNELS:
        return None
    signature = runtime_features.get("slot_signature")
    if isinstance(signature, list) and signature:
        rows = []
        for index, row in enumerate(signature):
            if not isinstance(row, dict) or row.get("slot_index") != index:
                raise RuntimeError("latency context needs ordered slots")
            rows.append([int(row["token_count"]), int(row["position"])])
        return {
            "phase": str(runtime_features.get("phase", "")),
            "slot_token_positions": rows,
        }
    required = {"phase", "effective_batch", "tokens_per_slot", "position"}
    if required.issubset(runtime_features):
        batch = int(runtime_features["effective_batch"])
        tokens = int(runtime_features["tokens_per_slot"])
        position = int(runtime_features["position"])
        if batch < 1 or tokens < 1 or position < 0:
            raise RuntimeError("latency context is out of range")
        return {
            "phase": str(runtime_features["phase"]),
            "slot_token_positions": [[tokens, position] for _ in range(batch)],
        }
    raise RuntimeError("runtime features lack latency-context position coordinates")


def validate_latency_feature_projection(
    exact_features: dict[str, Any], projected_features: dict[str, Any]
) -> str | None:
    """Validate a lossless homogeneous-shape projection for latency fitting."""
    required = {
        "program",
        "tp_world_size",
        "mtp_tokens",
        "prefix_cache",
        "sampling",
        "phase",
        "request_bucket",
        "effective_batch",
        "decision_rows",
        "prefill_chunk_limit",
        "shape_kind",
        "tokens_per_slot",
        "position",
        "kv_block_count",
        "completes_prefill",
        "state_slot_layout",
    }
    missing = sorted(required - set(projected_features))
    if missing:
        return f"missing projected latency features {missing}"
    if set(projected_features) != required:
        return f"unknown projected latency features {sorted(set(projected_features) - required)}"
    for name in (
        "program",
        "tp_world_size",
        "mtp_tokens",
        "prefix_cache",
        "sampling",
        "phase",
        "request_bucket",
        "effective_batch",
        "decision_rows",
        "prefill_chunk_limit",
    ):
        if projected_features[name] != exact_features.get(name):
            return f"projected {name} does not match exact runtime feature"
    if projected_features["shape_kind"] != "homogeneous":
        return "only homogeneous batch shapes may use latency projection"
    if projected_features["state_slot_layout"] != "dense_zero_based":
        return "projected state slot layout must be dense_zero_based"
    signature = exact_features.get("slot_signature")
    if not isinstance(signature, list) or not signature:
        return "exact runtime features have no slot_signature"
    batch = int(projected_features["effective_batch"])
    if len(signature) != batch:
        return "slot signature length does not match effective batch"
    tokens = int(projected_features["tokens_per_slot"])
    position = int(projected_features["position"])
    completes = bool(projected_features["completes_prefill"])
    if tokens < 1 or position < 0:
        return "projected token count and position must be valid"
    for index, row in enumerate(signature):
        expected = {
            "slot_index": index,
            "phase": projected_features["phase"],
            "token_count": tokens,
            "position": position,
            "end_position": position + tokens,
            "completes_prefill": completes,
            "sampling": projected_features["sampling"],
            "state_slot": index,
        }
        if row != expected:
            return f"slot signature row {index} is not represented by the projection"
    if int(projected_features["kv_block_count"]) != (
        position + tokens + 127
    ) // 128:
        return "projected KV block count does not match position and token count"
    if int(exact_features.get("actual_rows", -1)) != batch * tokens:
        return "exact actual_rows does not match projected homogeneous shape"
    if int(exact_features.get("max_request_tokens", -1)) != tokens:
        return "exact max_request_tokens does not match projected token count"
    if int(exact_features.get("max_position", -1)) != position + tokens:
        return "exact max_position does not match projected position"
    allocated = int(exact_features.get("allocated_rows", -1))
    if allocated < batch * tokens or allocated % 16:
        return "exact allocated_rows is not a valid tile extent"
    return None


def validate_simulation_feature_variant(
    child_program: str, features: dict[str, Any]
) -> str | None:
    if child_program == "zero_state":
        required = {"program", "tp_world_size", "mtp_tokens", "prefix_cache"}
        missing = sorted(required - set(features))
        if missing:
            return f"missing Qwen3.8 lifecycle features {missing}"
        return None
    if child_program not in {
        "model_fwd",
        "packed_greedy_fwd",
        "drafter_fwd",
        "teacher_return_fwd",
    }:
        return f"unsupported dynamic child program {child_program}"
    if "shape_kind" in features:
        try:
            batch = int(features.get("effective_batch", -1))
            tokens = int(features.get("tokens_per_slot", -1))
            position = int(features.get("position", -1))
        except (TypeError, ValueError):
            return "projected BQP coordinates must be integers"
        if not 1 <= batch <= 16 or not 1 <= tokens <= 32:
            return "projected BQP batch and query coordinates are out of range"
        if position < 0 or position + tokens > 512:
            return "projected BQP prefix coordinate is out of range"
        phase = features.get("phase")
        if phase == "decode" and (tokens != 1 or position < 1):
            return "projected decode shape requires Q=1 and P>0"
        if phase not in {"prefill", "decode"}:
            return "projected BQP phase is unsupported"
        exact = {
            name: features.get(name)
            for name in (
                "program",
                "tp_world_size",
                "mtp_tokens",
                "prefix_cache",
                "sampling",
                "phase",
                "request_bucket",
                "effective_batch",
                "decision_rows",
                "prefill_chunk_limit",
            )
        }
        exact.update(
            {
                "actual_rows": batch * tokens,
                "allocated_rows": ((batch * tokens + 15) // 16) * 16,
                "max_request_tokens": tokens,
                "max_position": position + tokens,
                "slot_signature": [
                    {
                        "slot_index": index,
                        "phase": phase,
                        "token_count": tokens,
                        "position": position,
                        "end_position": position + tokens,
                        "completes_prefill": bool(features.get("completes_prefill")),
                        "sampling": features.get("sampling"),
                        "state_slot": index,
                    }
                    for index in range(batch)
                ],
            }
        )
        return validate_latency_feature_projection(exact, features)
    required = {
        "program",
        "tp_world_size",
        "mtp_tokens",
        "prefix_cache",
        "sampling",
        "phase",
        "request_bucket",
        "effective_batch",
        "actual_rows",
        "allocated_rows",
        "max_request_tokens",
        "max_position",
        "decision_rows",
    }
    missing = sorted(required - set(features))
    if missing:
        return f"missing Qwen3.8 features {missing}"
    if int(features["tp_world_size"]) != 2:
        return "Qwen3.8 standalone simulation requires TP2"
    return None


def apply_profile_control_evidence(
    tasks: list[dict[str, Any]], evidence: dict[str, Any]
) -> None:
    if evidence.get("schema_version") != 1 or evidence.get("kind") != "fixed_token":
        raise ValueError("Qwen3.8 control evidence must be a schema-v1 fixed_token record")
    token_id = evidence.get("token_id")
    if not isinstance(token_id, int) or not 0 <= token_id < 248320:
        raise ValueError("Qwen3.8 control evidence has an invalid token_id")
    source = str(evidence.get("source_workload", "")).strip()
    dispatch_ordinal = evidence.get("dispatch_ordinal")
    if not source or not isinstance(dispatch_ordinal, int) or dispatch_ordinal < 1:
        raise ValueError("Qwen3.8 control evidence lacks source/dispatch identity")
    matched = 0
    for task in tasks:
        if "qwen_greedy_local_merge" not in str(task.get("task_name", "")):
            continue
        task.setdefault("metadata", {})["control_evidence"] = {
            "token_id": token_id,
            "source_workload": source,
            "dispatch_ordinal": dispatch_ordinal,
        }
        matched += 1
    if matched not in (0, 1):
        raise ValueError(f"Qwen3.8 control evidence matched {matched} greedy merge tasks")


def simulation_control_directives(
    task: dict[str, Any], token_id: int
) -> list[dict[str, Any]]:
    name = str(task.get("task_name", ""))
    metadata = task.get("metadata", {})
    evidence = metadata.get("control_evidence")
    if isinstance(evidence, dict) and "qwen_greedy_local_merge" in name:
        token_id = int(evidence["token_id"])
    rank = int(metadata.get("chip_rank", -1))
    if rank not in (0, 1):
        return []
    shard_token = int(token_id) + rank * 124160
    if "qwen_greedy_local_merge" in name:
        return [
            {
                "strategy": "qwen38_greedy_merge",
                "arg_index": 0,
                "score_arg_index": 0,
                "status_arg_index": 1,
                "token_arg_index": 2,
                "valid_arg_index": 6,
                "token_id": shard_token,
                "score": 1.0 if rank == 0 else 0.0,
                "chip_rank": rank,
            }
        ]
    if "qwen_pack_local_decision" in name:
        return [
            {
                "strategy": "qwen38_pack_decision",
                "arg_index": 0,
                "token_arg_index": 1,
                "score_arg_index": 2,
                "status_arg_index": 3,
                "chip_rank": rank,
            }
        ]
    return []


def sleep_control_source(outputs: list[dict[str, Any]]) -> str | None:
    if not outputs:
        return None
    if len(outputs) != 1:
        raise RuntimeError(f"Qwen3.8 control stub expects one directive: {outputs!r}")
    output = outputs[0]
    strategy = output.get("strategy")
    if strategy == "qwen38_greedy_merge":
        score_arg = int(output["score_arg_index"])
        status_arg = int(output["status_arg_index"])
        token_arg = int(output["token_arg_index"])
        valid_arg = int(output["valid_arg_index"])
        token = int(output["token_id"])
        score = float(output["score"])
        score_text = format(score, ".9g")
        if "." not in score_text and "e" not in score_text.lower():
            score_text += ".0"
        return f'''
    if (args != nullptr && args[{score_arg}] != 0 && args[{status_arg}] != 0 &&
        args[{token_arg}] != 0 && args[{valid_arg}] != 0) {{
        __gm__ Tensor *score_tensor = reinterpret_cast<__gm__ Tensor *>(args[{score_arg}]);
        __gm__ Tensor *status_tensor = reinterpret_cast<__gm__ Tensor *>(args[{status_arg}]);
        __gm__ Tensor *token_tensor = reinterpret_cast<__gm__ Tensor *>(args[{token_arg}]);
        __gm__ Tensor *valid_tensor = reinterpret_cast<__gm__ Tensor *>(args[{valid_arg}]);
        __gm__ float *scores = reinterpret_cast<__gm__ float *>(score_tensor->buffer.addr);
        __gm__ int32_t *statuses = reinterpret_cast<__gm__ int32_t *>(status_tensor->buffer.addr);
        __gm__ int32_t *tokens = reinterpret_cast<__gm__ int32_t *>(token_tensor->buffer.addr);
        __gm__ int32_t *valid = reinterpret_cast<__gm__ int32_t *>(valid_tensor->buffer.addr);
        const uint32_t rows = token_tensor->shapes[0];
        const uint32_t cols = token_tensor->shapes[1];
        for (uint32_t row = 0; row < rows; ++row) {{
            const bool active = valid[valid_tensor->start_offset + row * valid_tensor->strides[0]] != 0;
            for (uint32_t col = 0; col < cols; ++col) {{
                const uint64_t token_offset = token_tensor->start_offset + row * token_tensor->strides[0] + col * token_tensor->strides[1];
                const uint64_t score_offset = score_tensor->start_offset + row * score_tensor->strides[0] + col * score_tensor->strides[1];
                const uint64_t status_offset = status_tensor->start_offset + row * status_tensor->strides[0] + col * status_tensor->strides[1];
                tokens[token_offset] = 0;
                scores[score_offset] = 0.0f;
                statuses[status_offset] = 0;
            }}
            const uint64_t token_offset = token_tensor->start_offset + row * token_tensor->strides[0];
            const uint64_t score_offset = score_tensor->start_offset + row * score_tensor->strides[0];
            const uint64_t status_offset = status_tensor->start_offset + row * status_tensor->strides[0];
            tokens[token_offset] = active ? {token} : -1;
            scores[score_offset] = active ? {score_text}f : 0.0f;
            statuses[status_offset] = active ? 1 : 0;
            dcci(tokens + token_offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
            dcci(scores + score_offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
            dcci(statuses + status_offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
        }}
    }}
'''
    if strategy == "qwen38_pack_decision":
        output_arg = int(output["arg_index"])
        token_arg = int(output["token_arg_index"])
        score_arg = int(output["score_arg_index"])
        status_arg = int(output["status_arg_index"])
        return f'''
    if (args != nullptr && args[{output_arg}] != 0 && args[{token_arg}] != 0 &&
        args[{score_arg}] != 0 && args[{status_arg}] != 0) {{
        __gm__ Tensor *output_tensor = reinterpret_cast<__gm__ Tensor *>(args[{output_arg}]);
        __gm__ Tensor *token_tensor = reinterpret_cast<__gm__ Tensor *>(args[{token_arg}]);
        __gm__ Tensor *score_tensor = reinterpret_cast<__gm__ Tensor *>(args[{score_arg}]);
        __gm__ Tensor *status_tensor = reinterpret_cast<__gm__ Tensor *>(args[{status_arg}]);
        __gm__ float *records = reinterpret_cast<__gm__ float *>(output_tensor->buffer.addr);
        __gm__ int32_t *tokens = reinterpret_cast<__gm__ int32_t *>(token_tensor->buffer.addr);
        __gm__ float *scores = reinterpret_cast<__gm__ float *>(score_tensor->buffer.addr);
        __gm__ int32_t *statuses = reinterpret_cast<__gm__ int32_t *>(status_tensor->buffer.addr);
        const uint32_t rows = output_tensor->shapes[0];
        const uint32_t cols = output_tensor->shapes[1];
        for (uint32_t row = 0; row < rows; ++row) {{
            for (uint32_t col = 0; col < cols; ++col) {{
                records[output_tensor->start_offset + row * output_tensor->strides[0] + col * output_tensor->strides[1]] = 0.0f;
            }}
            const uint64_t output_offset = output_tensor->start_offset + row * output_tensor->strides[0];
            records[output_offset] = static_cast<float>(tokens[token_tensor->start_offset + row * token_tensor->strides[0]]);
            records[output_offset + output_tensor->strides[1]] = scores[score_tensor->start_offset + row * score_tensor->strides[0]];
            records[output_offset + 2 * output_tensor->strides[1]] = static_cast<float>(statuses[status_tensor->start_offset + row * status_tensor->strides[0]]);
            dcci(records + output_offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
        }}
    }}
'''
    return None


def profile_control_outputs(task: dict[str, Any], task_name: str) -> list[dict[str, Any]]:
    """Describe Qwen3.8 packed-greedy records without leaking this ABI into generic code."""
    if "qwen_pack_local_decision" not in task_name:
        return []
    outputs: list[dict[str, Any]] = []
    for arg in task.get("args", []):
        if str(arg.get("type", "")).upper() not in {"OUTPUT", "OUTPUT_EXISTING", "INOUT"}:
            continue
        if str(arg.get("dtype", "")).upper() not in {"FLOAT32", "FP32"}:
            continue
        shape = arg.get("shape", [])
        if not isinstance(shape, list) or len(shape) != 2 or int(shape[-1]) != 16:
            continue
        outputs.append(
            {
                "name": "packed_decision",
                "role": "control",
                "dtype": "float32",
                "shape": shape,
                "arg_index": int(arg["idx"]),
                "record_fields": {"token_id": 0, "score": 1, "status": 2, "padding": [3, 15]},
                "owner": "chip_rank",
            }
        )
    return outputs


def _separated_memory_info(
    profile: Any,
    *,
    actual_free: int,
    actual_total: int,
    committed: int,
    baseline: int,
    exact_memory_info: Any,
) -> tuple[tuple[int, int], dict[str, int | str]]:
    """Keep simulator-only HBM out of the emulated native capacity view."""
    physical_used = actual_total - actual_free
    native_runtime_used = int(profile.driver_visible_non_kv_bytes)
    simulator_physical = max(0, physical_used - native_runtime_used)
    logical = exact_memory_info(
        profile,
        actual_free=actual_free,
        actual_total=actual_total,
        committed=committed,
        baseline=baseline,
        excluded_physical_bytes=simulator_physical,
    )
    return logical, {
        "accounting_policy": "separate_native_logical_from_simulator_physical",
        "actual_free_after_prepare_bytes": actual_free,
        "actual_physical_used_bytes": physical_used,
        "native_runtime_footprint_bytes": native_runtime_used,
        "simulator_physical_overhead_bytes": simulator_physical,
        "native_logical_free_bytes": int(logical[0]),
    }


def _empty_device_preflight() -> list[int]:
    raw = os.environ.get("PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT", "").strip()
    if not raw:
        raise RuntimeError("standalone virtual memory requires an empty-device preflight")
    try:
        record = json.loads(raw)
    except ValueError as error:
        raise RuntimeError("standalone empty-device preflight is invalid JSON") from error
    devices = record.get("physical_devices")
    if (
        record.get("schema_version") != 1
        or record.get("status") != "empty"
        or not isinstance(devices, list)
        or len(devices) != 2
        or len(set(devices)) != 2
        or any(not isinstance(device, int) or device < 0 for device in devices)
    ):
        raise RuntimeError("standalone empty-device preflight is incomplete")
    return list(devices)


def _assert_exclusive_device_processes(devices: list[int]) -> None:
    import re
    import subprocess

    pattern = re.compile(r"Process id:(\d+)\s+Process name:.*?Process memory\(MB\):(\d+)")
    counts: dict[int, int] = {}
    for device in devices:
        result = subprocess.run(
            ["npu-smi", "info", "-t", "proc-mem", "-i", str(device)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"npu-smi admission process check failed for NPU {device}")
        counts[device] = len(pattern.findall(result.stdout))
    invalid = {device: count for device, count in counts.items() if count != 1}
    if invalid:
        raise RuntimeError(
            "standalone device lease changed after empty preflight; "
            f"expected one simulator process per NPU, got {invalid}"
        )


def install_virtual_memory(
    *,
    profile: Any,
    model: dict[str, Any] | None,
    controller: Any,
    worker_class: Any,
    distributed_worker_class: Any,
    original_alloc_tensor: Any,
    original_memory_info: Any,
    exact_memory_info: Any,
    shape_nbytes: Any,
    compensate_duration: Any,
    memory_audit_path: Path,
) -> None:
    """Reserve exact rank-local VA extents while skipping checkpoint payload upload."""
    _validate_memory_profile_identity(profile)
    profile_domains = profile.allocation_domains
    profile_policy = profile_domains["runtime_policy_bytes_per_rank"]
    profile_support = getattr(profile, "support_domain", None)
    if not isinstance(profile_support, dict):
        raise RuntimeError("Qwen3.8 memory profile lacks support_domain")
    import math
    import time

    import torch

    from serving.runtime import TP_BANK_SPECS, TensorParallelRunner
    from serving.weight import TextWeights

    phase_state: dict[str, Any] = {"phase": None, "bytes": {}, "state_index": 0}
    memory_baselines: dict[tuple[int, int], int] = {}
    memory_accounting: dict[int, dict[str, int | str]] = {}
    physical_devices = _empty_device_preflight()
    device_lease_verified = False

    class MetadataTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            self.shape = torch.Size(shape)
            self.dtype = dtype

        def numel(self) -> int:
            return math.prod(self.shape)

        def element_size(self) -> int:
            return torch.empty((), dtype=self.dtype).element_size()

    def sharded_banks(self, rank: int):
        if rank not in (0, 1):
            raise ValueError("Qwen3.8 simulation requires ranks 0 and 1")
        for name, shape, dtype_name in TP_BANK_SPECS:
            yield name, MetadataTensor(tuple(shape), getattr(torch, dtype_name))

    TextWeights.sharded_banks = sharded_banks

    def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
        phase = phase_state["phase"]
        if phase is None:
            return original_alloc_tensor(self, shape, dtype, init=init, worker_id=worker_id)
        byte_count = int(shape_nbytes(shape, dtype))
        if init is not None and int(init.numel()) * int(init.element_size()) != byte_count:
            raise RuntimeError(f"{phase} init bytes do not match logical tensor bytes")
        result = controller.allocate(
            phase,
            byte_count,
            lambda: original_alloc_tensor(self, shape, dtype, init=None, worker_id=worker_id),
        )
        phase_state["bytes"][phase] = int(phase_state["bytes"].get(phase, 0)) + byte_count
        return result

    def device_memory_info(worker, worker_id=0):
        nonlocal device_lease_verified
        actual_free, actual_total = original_memory_info(worker, worker_id)
        committed = int(worker.committed_device_memory(worker_id))
        key = (id(worker), int(worker_id))
        baseline = memory_baselines.setdefault(key, committed)
        if int(worker_id) >= len(physical_devices):
            raise RuntimeError(f"memory query has no physical-device identity for rank {worker_id}")
        if not device_lease_verified:
            _assert_exclusive_device_processes(physical_devices)
            device_lease_verified = True
        logical, accounting = _separated_memory_info(
            profile,
            actual_free=actual_free,
            actual_total=actual_total,
            committed=committed,
            baseline=baseline,
            exact_memory_info=exact_memory_info,
        )
        memory_accounting[int(worker_id)] = accounting
        return logical

    original_allocate = TensorParallelRunner._allocate
    original_start = TensorParallelRunner.start
    original_check_memory_admission = TensorParallelRunner._check_memory_admission

    def check_memory_admission(self):
        support_actual = {
            "max_model_len": int(self.settings.max_model_len),
            "max_num_batched_tokens": int(self.settings.max_num_batched_tokens),
            "max_num_seqs": int(self.settings.max_num_seqs),
            "mtp_tokens": int(self.settings.speculative_tokens),
            "prefix_cache": bool(self.settings.prefix_cache),
        }
        support_mismatches = {
            key: (profile_support.get(key), value)
            for key, value in support_actual.items()
            if profile_support.get(key) != value
        }
        policy_actual = {
            "ring_heaps": [int(value) for value in self.resource_policy["ring_heap_bytes"]],
            "communication_live": int(self.resource_policy["communication_live_bytes"]),
            "dynamic_scratch": int(self.resource_policy["scratch_bytes"]),
            "host_argument_staging": int(self.resource_policy["host_argument_staging_bytes"]),
            "reset_staging_reserve": int(self.resource_policy["reset_staging_reserve_bytes"]),
            "native_future_margin": int(self.resource_policy["native_future_margin_bytes"]),
            "future_bytes_after_prepare": int(self.resource_policy["future_bytes_after_prepare"]),
        }
        policy_mismatches = {
            key: (profile_policy.get(key), value)
            for key, value in policy_actual.items()
            if profile_policy.get(key) != value
        }
        if support_mismatches or policy_mismatches:
            raise RuntimeError(
                "Qwen3.8 memory profile/live runner mismatch: "
                f"support={support_mismatches}, policy={policy_mismatches}"
            )
        original_check_memory_admission(self)
        physical_future = int(self.resource_policy["future_bytes_after_prepare"])
        admission_records: list[dict[str, Any]] = []
        for record in self.admission:
            rank = int(record["rank"])
            accounting = memory_accounting.get(rank)
            if accounting is None:
                raise RuntimeError(f"missing simulator memory accounting for rank {rank}")
            actual_free = int(accounting["actual_free_after_prepare_bytes"])
            record.update(accounting)
            record["simulator_required_physical_future_bytes"] = physical_future
            record["simulator_physical_headroom_bytes"] = actual_free - physical_future
            if physical_future > actual_free:
                raise RuntimeError(
                    f"Rank {rank} simulator needs {physical_future} physical bytes after arena "
                    f"preparation, has {actual_free}"
                )
            admission_records.append(
                {
                    "schema_version": 1,
                    "event": "sleep_memory_admission",
                    **record,
                }
            )
        for admission_record in admission_records:
            _append_json(memory_audit_path, admission_record)

    def allocate(self, shape, dtype, hosts=None):
        state_index: int | None = None
        if getattr(self, "_pypto_sleep_starting", False):
            if len(self.banks) < len(TP_BANK_SPECS):
                phase = "weight_materialize"
            else:
                state_index = int(phase_state["state_index"])
                if state_index >= len(_STATE_ALLOCATION_PHASES):
                    raise RuntimeError(
                        f"unexpected Qwen3.8 startup resident allocation index {state_index}"
                    )
                phase = _STATE_ALLOCATION_PHASES[state_index]
        else:
            phase = None
        if phase is None:
            return original_allocate(self, shape, dtype, hosts)
        previous = phase_state["phase"]
        if previous is not None:
            raise RuntimeError(f"nested standalone virtual memory phase: {previous} -> {phase}")
        phase_state["phase"] = phase
        try:
            return original_allocate(self, shape, dtype, hosts)
        finally:
            phase_state["phase"] = None
            if state_index is not None:
                phase_state["state_index"] = state_index + 1

    def start(self):
        phase_state["bytes"] = {}
        phase_state["state_index"] = 0
        self._pypto_sleep_starting = True
        started = time.perf_counter()
        try:
            result = original_start(self)
        finally:
            self._pypto_sleep_starting = False
        weight_bytes = int(phase_state["bytes"].get("weight_materialize", 0))
        state_domains = {
            phase: int(phase_state["bytes"].get(phase, 0))
            for phase in _STATE_ALLOCATION_PHASES
        }
        state_bytes = sum(state_domains.values())
        if int(phase_state["state_index"]) != len(_STATE_ALLOCATION_PHASES):
            raise RuntimeError(
                "Qwen3.8 startup resident allocation count changed: "
                f"{phase_state['state_index']} != {len(_STATE_ALLOCATION_PHASES)}"
            )
        expected_domains = getattr(profile, "allocation_domains")[
            "logical_extent_bytes_across_ranks"
        ]
        phase_to_domain = {
            "conv_state_materialize": "conv_state",
            "recurrent_state_materialize": "recurrent_state",
            "kv_key_pool_materialize": "kv_key_pool",
            "kv_value_pool_materialize": "kv_value_pool",
            "prefix_conv_mirror": "prefix_conv_mirrors",
            "prefix_recurrent_mirror": "prefix_recurrent_mirrors",
        }
        for phase, domain in phase_to_domain.items():
            expected = int(expected_domains[domain])
            if state_domains[phase] != expected:
                raise RuntimeError(
                    f"Qwen3.8 {domain} has {state_domains[phase]} bytes; expected {expected}"
                )
        weight_duration = float(profile.duration_us("weight_materialize", weight_bytes))
        state_duration = float(profile.duration_us("kv_materialize", state_bytes))
        total_duration = weight_duration + state_duration
        if total_duration > 0:
            compensate_duration("weight_state_materialize", total_duration, started)
        self._pypto_sleep_logical_memory = {
            "weight_materialize_bytes": weight_bytes,
            "resident_state_and_kv_bytes": state_bytes,
            "resident_domains": state_domains,
        }
        return result

    worker_class.alloc_tensor = alloc_tensor
    distributed_worker_class.device_memory_info = device_memory_info
    TensorParallelRunner._allocate = allocate
    TensorParallelRunner._check_memory_admission = check_memory_admission
    TensorParallelRunner.start = start


def install_step_timing(path: Path, *, warmup_per_feature: int = 0) -> None:
    """Record native scheduler-step wall time at the runner boundary."""
    if warmup_per_feature < 0:
        raise ValueError("warmup_per_feature must be non-negative")
    from serving.runtime import TensorParallelRunner

    original_execute = TensorParallelRunner._execute_model
    original_run_batch = TensorParallelRunner.run_batch
    active_features: dict[int, dict[str, Any]] = {}
    active_batch_shapes: dict[int, list[dict[str, Any]]] = {}
    ordinals: dict[str, int] = {}

    def execute_model(self, kind, slots, sequences, positions, *args, **kwargs):
        active_features[id(self)] = _model_features(
            self, kind, slots, sequences, positions
        )
        active_batch_shapes[id(self)] = _batch_shape_signature(
            self, slots, sequences, positions
        )
        return original_execute(
            self, kind, slots, sequences, positions, *args, **kwargs
        )

    def run_batch(self, slots):
        active_features.pop(id(self), None)
        active_batch_shapes.pop(id(self), None)
        started = time.perf_counter_ns()
        result = original_run_batch(self, slots)
        ended = time.perf_counter_ns()
        features = active_features.get(id(self))
        batch_shape = active_batch_shapes.get(id(self))
        if features is None or batch_shape is None:
            raise RuntimeError("scheduler-step timing observed no model feature or batch shape")
        key = json.dumps(features, sort_keys=True, separators=(",", ":"))
        ordinal = ordinals.get(key, 0) + 1
        ordinals[key] = ordinal
        _append_json(
            path,
            {
                "schema_version": 1,
                "wall_us": (ended - started) / 1000.0,
                "selected_features": features,
                "batch_shape_schema": 2,
                "slot_signature": batch_shape,
                "feature_ordinal": ordinal,
                "measurement_eligible": ordinal > warmup_per_feature,
                "evidence_kind": "native_runner_run_batch_wall",
            },
        )
        return result

    TensorParallelRunner._execute_model = execute_model
    TensorParallelRunner.run_batch = run_batch


def install_admission_gate(
    target: int,
    *,
    timeout_seconds: float = 60.0,
    repeat: bool = False,
    stabilization_seconds: float = 0.0,
) -> None:
    """Hold scheduler steps until an exact profile request wave is staged."""
    if target < 2:
        raise ValueError("profile admission target must be at least two")
    if timeout_seconds <= 0:
        raise ValueError("profile admission timeout must be positive")
    if stabilization_seconds < 0 or stabilization_seconds >= timeout_seconds:
        raise ValueError(
            "profile admission stabilization must be non-negative and less than timeout"
        )
    from serving.schedule import Scheduler

    original_step = Scheduler._step

    def gated_step(self):
        released = getattr(self, "_pypto_profile_gate_released", False)
        if repeat and released:
            with self.lock:
                active = len(self.active)
            if not active:
                self._pypto_profile_gate_released = False
                self._pypto_profile_gate_started = None
                self._pypto_profile_stabilization_started = None
                released = False
        if released:
            return original_step(self)
        self._stage_pending()
        with self.lock:
            staged = len(self.pending)
        if staged >= target:
            if stabilization_seconds:
                now = time.monotonic()
                stabilization_started = getattr(
                    self, "_pypto_profile_stabilization_started", None
                )
                if stabilization_started is None:
                    self._pypto_profile_stabilization_started = now
                    time.sleep(0.001)
                    return None
                if now - stabilization_started < stabilization_seconds:
                    time.sleep(0.001)
                    return None
            self._pypto_profile_gate_released = True
            trace = {"target": target, "staged": staged}
            if stabilization_seconds:
                trace["stabilization_seconds"] = stabilization_seconds
            self._trace("profile_admission_gate_released", **trace)
            return original_step(self)
        if staged:
            started = getattr(self, "_pypto_profile_gate_started", None)
            if started is None:
                started = time.monotonic()
                self._pypto_profile_gate_started = started
            if time.monotonic() - started > timeout_seconds:
                raise RuntimeError(
                    f"profile admission gate timed out with {staged}/{target} staged requests"
                )
        time.sleep(0.001)
        return None

    Scheduler._step = gated_step


def _project_timewarp_bqp_features(requested: dict[str, Any]) -> dict[str, Any]:
    signature = requested.get("slot_signature")
    if not isinstance(signature, list) or not signature:
        raise RuntimeError("timewarp BQP projection requires an ordered slot signature")
    first = signature[0]
    required = {
        "slot_index", "phase", "token_count", "position", "end_position",
        "completes_prefill", "sampling", "state_slot",
    }
    if any(not isinstance(row, dict) or not required.issubset(row) for row in signature):
        raise RuntimeError("timewarp BQP projection has an incomplete slot signature")
    phase = first["phase"]
    tokens = int(first["token_count"])
    position = int(first["position"])
    sampling = first["sampling"]
    if any(
        row["slot_index"] != index
        or row["state_slot"] != index
        or row["phase"] != phase
        or int(row["token_count"]) != tokens
        or int(row["position"]) != position
        or int(row["end_position"]) != position + tokens
        or row["sampling"] != sampling
        for index, row in enumerate(signature)
    ):
        raise RuntimeError(
            "timewarp BQP projection only supports homogeneous dense-zero-based shapes"
        )
    projected = {
        name: requested[name]
        for name in (
            "program", "tp_world_size", "mtp_tokens", "prefix_cache", "sampling",
            "phase", "request_bucket", "effective_batch", "decision_rows",
            "prefill_chunk_limit",
        )
        if name in requested
    }
    projected.update(
        {"bqp_query_tokens": tokens, "bqp_position": position}
    )
    return projected


def _causal_dispatch_identity(program: str, rank: int) -> int:
    if rank not in (0, 1):
        raise RuntimeError(f"unsupported causal TP rank {rank}")
    return (rank << 24) | int(hashlib.sha256(program.encode("ascii")).hexdigest()[:6], 16)


def _merge_causal_runtime_records(
    expected: set[str],
    records: dict[tuple[str, int], dict[str, Any]],
) -> tuple[int, int]:
    """Merge exact TP2 child horizons on the observed host call timeline."""
    expected_keys = {(program, rank) for program in expected for rank in (0, 1)}
    actual_keys = set(records)
    if actual_keys != expected_keys:
        raise RuntimeError(
            "causal runtime rank/program coverage mismatch: "
            f"missing={sorted(expected_keys - actual_keys)}, "
            f"extra={sorted(actual_keys - expected_keys)}"
        )
    rank_frontier = {0: 0, 1: 0}
    ordered = sorted(
        expected,
        key=lambda program: max(
            int(records[(program, rank)]["called_offset_ns"]) for rank in (0, 1)
        ),
    )
    for program in ordered:
        start = max(
            rank_frontier[0],
            rank_frontier[1],
            int(records[(program, 0)]["called_offset_ns"]),
            int(records[(program, 1)]["called_offset_ns"]),
        )
        duration = max(
            int(records[(program, 0)]["horizon_ns"]),
            int(records[(program, 1)]["horizon_ns"]),
        )
        finish = start + duration
        rank_frontier[0] = finish
        rank_frontier[1] = finish
    return rank_frontier[0], len(ordered)


def _merge_tp_task_replay_records(
    expected: set[str],
    records: dict[tuple[str, int], dict[str, Any]],
    graph_duration_ns: dict[str, int],
) -> tuple[int, int]:
    expected_keys = {(program, rank) for program in expected for rank in (0, 1)}
    if set(records) != expected_keys or set(graph_duration_ns) != expected:
        raise RuntimeError("TP task replay coverage does not match runtime rank/program coverage")
    rank_frontier = {0: 0, 1: 0}
    ordered = sorted(
        expected,
        key=lambda program: max(
            int(records[(program, rank)]["called_offset_ns"]) for rank in (0, 1)
        ),
    )
    for program in ordered:
        start = max(
            rank_frontier[0],
            rank_frontier[1],
            int(records[(program, 0)]["called_offset_ns"]),
            int(records[(program, 1)]["called_offset_ns"]),
        )
        duration = int(graph_duration_ns[program])
        if duration <= 0:
            raise RuntimeError(f"invalid paired TP task graph duration for {program}: {duration}")
        finish = start + duration
        rank_frontier[0] = finish
        rank_frontier[1] = finish
    return rank_frontier[0], len(ordered)


def install_timewarp(
    *,
    plan: dict[str, Any],
    timekeeper: Any,
    client: Any,
    sleep_hook: Any,
    validate_graph: Any,
    report_graph: Any,
) -> None:
    """Bridge standalone batches to batch-end causal virtual time."""
    import os
    import threading
    import time as real_time

    import serving.schedule as schedule_module
    from pypto.runtime import distributed_runner
    from serving.runtime import TensorParallelRunner

    strategy = str(plan.get("timewarp", {}).get("execution_strategy", ""))
    clock = timekeeper.SharedClock(os.environ["PYPTO_TIMEWARP_CLOCK"])

    class VirtualScheduleTime:
        def monotonic_ns(self) -> int:
            return int(clock.now_ns())

        def __getattr__(self, name: str) -> Any:
            return getattr(real_time, name)

    schedule_module.time = VirtualScheduleTime()
    original_request_state = schedule_module.RequestState

    def request_state(*args: Any, **kwargs: Any) -> Any:
        value = original_request_state(*args, **kwargs)
        value.submitted_ns = int(clock.now_ns())
        return value

    schedule_module.RequestState = request_state

    original_execute = TensorParallelRunner._execute_model
    original_worker_call = TensorParallelRunner._worker_call
    original_run_batch = TensorParallelRunner.run_batch

    # Retain the explicit analytical-graph mode as a rejected diagnostic. The
    # acceptance strategy below never calls report_graph.
    if strategy == "diagnostic_zero_duration_analytical_graph":
        def diagnostic_worker_call(self, method, *args, **kwargs):
            if method == "run" and args and _program_name(args[0]) == "zero":
                features = _aux_features("zero")
                for child_name in _child_program_names(args[0]):
                    report_graph(child_name, features)
            return original_worker_call(self, method, *args, **kwargs)

        def diagnostic_execute(self, kind, slots, sequences, positions, previous=None, snapshot_mode=0):
            parent = self.programs[kind]
            features = _project_timewarp_bqp_features(
                _model_features(self, kind, slots, sequences, positions)
            )
            for child_name in _child_program_names(parent):
                report_graph(child_name, features)
            return original_execute(self, kind, slots, sequences, positions, previous, snapshot_mode)

        diagnostic_step_id = 0

        def diagnostic_run_batch(self, slots):
            nonlocal diagnostic_step_id
            diagnostic_step_id += 1
            key = client.step_key(0, diagnostic_step_id)
            previous = client.current_step()
            client.begin_step(key)
            client.set_current_step(key)
            try:
                result = original_run_batch(self, slots)
                client.seal_step(key)
                client.wait_step(key)
                return result
            finally:
                client.set_current_step(previous)

        TensorParallelRunner._execute_model = diagnostic_execute
        TensorParallelRunner._worker_call = diagnostic_worker_call
        TensorParallelRunner.run_batch = diagnostic_run_batch
        return

    if strategy not in {
        "native_control_flow_causal_virtual_time",
        "native_control_flow_tp_task_causal_replay",
    }:
        raise RuntimeError(f"unsupported standalone timewarp strategy {strategy!r}")
    tp_task_replay = strategy == "native_control_flow_tp_task_causal_replay"

    result_raw = os.environ.get("PYPTO_CAUSAL_TIMEWARP_RESULTS", "").strip()
    if not result_raw:
        raise RuntimeError("PYPTO_CAUSAL_TIMEWARP_RESULTS is required for causal virtual time")
    result_path = Path(result_raw).resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if result_path.exists() and result_path.stat().st_size:
        raise RuntimeError(f"causal result stream is not empty: {result_path}")
    result_path.touch(exist_ok=True)

    class BatchCausalTimeline:
        def __init__(self) -> None:
            self.started_ns = real_time.perf_counter_ns()
            self.expected: set[str] | None = None
            self.call_offsets: dict[tuple[str, int], int] = {}
            self.records: dict[tuple[str, int], dict[str, Any]] = {}
            self.graph_duration_ns: dict[str, int] = {}
            self.lock = threading.Lock()

        def configure(self, children: list[str], features: dict[str, Any]) -> None:
            expected = set(children)
            if not expected or len(expected) != len(children):
                raise RuntimeError(f"invalid causal child program set: {children}")
            graph_duration_ns: dict[str, int] = {}
            tp_graph_count = 0
            for child in children:
                model = validate_graph(child, features)
                if tp_task_replay:
                    if model.get("scheduler") != "paired_tp2_task_dag_resource_list_v1":
                        raise RuntimeError(f"invalid paired TP task graph for {child}: {model}")
                    if bool(model.get("tp_protocol_virtualized", False)):
                        if int(model.get("tp_wait_rendezvous_count", 0)) <= 0:
                            raise RuntimeError(f"paired TP task graph has no rendezvous: {child}")
                        tp_graph_count += 1
                    duration_ns = round(float(model["duration_us"]) * 1000.0)
                    if duration_ns <= 0:
                        raise RuntimeError(f"paired TP task graph has invalid duration: {child}")
                    graph_duration_ns[child] = duration_ns
            if tp_task_replay and tp_graph_count == 0:
                raise RuntimeError("paired TP task batch contains no virtualized TP protocol")
            with self.lock:
                if self.expected is not None and self.expected != expected:
                    raise RuntimeError(
                        f"one batch selected multiple child program sets: {self.expected} vs {expected}"
                    )
                self.expected = expected
                self.graph_duration_ns = graph_duration_ns

        def record_call(self, program: str, worker: int, called_ns: int) -> None:
            key = (program, worker)
            with self.lock:
                if self.expected is None or program not in self.expected:
                    raise RuntimeError(f"unexpected runtime causal program {program!r}")
                if key in self.call_offsets:
                    raise RuntimeError(f"duplicate runtime causal submit for {program} rank {worker}")
                self.call_offsets[key] = called_ns - self.started_ns

        def ingest(self, values: list[dict[str, Any]]) -> None:
            with self.lock:
                if self.expected is None:
                    raise RuntimeError("causal batch observed no model dispatch")
                expected_by_identity = {
                    _causal_dispatch_identity(program, rank): (program, rank)
                    for program in self.expected
                    for rank in (0, 1)
                }
                call_offsets = dict(self.call_offsets)
            if set(call_offsets) != set(expected_by_identity.values()):
                raise RuntimeError("causal submit rank/program coverage is incomplete")
            for record in values:
                identity = int(record.get("dispatch_identity", 0))
                if int(record.get("magic", 0)) != 0x5059544F43545731:
                    raise RuntimeError(f"runtime causal metadata was not activated: {record}")
                key = expected_by_identity.get(identity)
                if key is None:
                    raise RuntimeError(f"unknown runtime causal dispatch identity {identity:#x}")
                horizon_ticks = int(record.get("horizon_ticks", 0))
                modeled = int(record.get("modeled_subtasks", 0))
                total = int(record.get("total_subtasks", 0))
                if horizon_ticks <= 0 or modeled <= 0 or total < modeled:
                    raise RuntimeError(f"invalid runtime causal result for {key}: {record}")
                with self.lock:
                    if key in self.records:
                        raise RuntimeError(f"duplicate runtime causal result for {key}")
                    self.records[key] = {
                        **record,
                        "called_offset_ns": call_offsets[key],
                        "horizon_ns": horizon_ticks * 20,
                    }

        def finish(self) -> tuple[int, int]:
            with self.lock:
                if self.expected is None:
                    raise RuntimeError("causal batch observed no model dispatch")
                records = dict(self.records)
                expected = set(self.expected)
                graph_duration_ns = dict(self.graph_duration_ns)
            if tp_task_replay:
                return _merge_tp_task_replay_records(
                    expected, records, graph_duration_ns
                )
            return _merge_causal_runtime_records(expected, records)

    state_lock = threading.Lock()
    active_timeline: BatchCausalTimeline | None = None
    consumed_offset = 0
    original_submit_chip = distributed_runner._submit_chip

    def read_runtime_results() -> list[dict[str, Any]]:
        nonlocal consumed_offset
        with state_lock:
            with result_path.open("r", encoding="ascii") as stream:
                stream.seek(consumed_offset)
                lines = [line for line in stream if line.strip()]
                consumed_offset = stream.tell()
        values = [json.loads(line) for line in lines]
        if any(value.get("schema_version") != 1 for value in values):
            raise RuntimeError(f"invalid causal result schema: {values}")
        return values

    def await_runtime_results(expected_count: int) -> list[dict[str, Any]]:
        deadline = real_time.monotonic() + 60.0
        values: list[dict[str, Any]] = []
        while len(values) < expected_count:
            values.extend(read_runtime_results())
            if len(values) >= expected_count:
                break
            if real_time.monotonic() >= deadline:
                raise RuntimeError(
                    f"timed out awaiting causal child completion: {len(values)}/{expected_count} results"
                )
            real_time.sleep(0.001)
        if len(values) != expected_count:
            raise RuntimeError(
                f"causal child completion count mismatch: {len(values)} != {expected_count}"
            )
        return values

    def submit_chip(orch, callable_id, task_args, config, worker):
        nonlocal active_timeline
        with state_lock:
            timeline = active_timeline
        called_ns = real_time.perf_counter_ns()
        result = original_submit_chip(orch, callable_id, task_args, config, worker)
        if timeline is None:
            return result
        program = getattr(orch, "_dfx_chip_names", {}).get(id(callable_id))
        if not program:
            raise RuntimeError("causal child dispatch has no runtime program identity")
        if worker is None:
            raise RuntimeError(f"causal child dispatch {program} is not rank-bound")
        timeline.record_call(str(program), int(worker), called_ns)
        return result

    def execute_model(self, kind, slots, sequences, positions, previous=None, snapshot_mode=0):
        with state_lock:
            timeline = active_timeline
        if timeline is None:
            raise RuntimeError("model dispatch occurred outside a causal batch")
        parent = self.programs[kind]
        features = _project_timewarp_bqp_features(
            _model_features(self, kind, slots, sequences, positions)
        )
        timeline.configure(_child_program_names(parent), features)
        return original_execute(self, kind, slots, sequences, positions, previous, snapshot_mode)

    step_id = 0

    def run_batch(self, slots):
        nonlocal step_id, active_timeline, consumed_offset
        step_id += 1
        key = client.step_key(0, step_id)
        previous = client.current_step()
        client.begin_step(key, defer_clock=True)
        client.set_current_step(key)
        timeline = BatchCausalTimeline()
        with state_lock:
            if active_timeline is not None:
                raise RuntimeError("overlapping standalone causal batches are unsupported")
            with result_path.open("rb") as stream:
                consumed_offset = stream.seek(0, os.SEEK_END)
            active_timeline = timeline
        try:
            result = original_run_batch(self, slots)
            timeline.ingest(await_runtime_results(4))
            duration_ns, event_count = timeline.finish()
            client.complete_step(key, duration_ns, event_count)
            return result
        finally:
            with state_lock:
                active_timeline = None
            client.set_current_step(previous)

    distributed_runner._submit_chip = submit_chip
    TensorParallelRunner._execute_model = execute_model
    TensorParallelRunner.run_batch = run_batch


def install_sleep_graph_budget(
    *,
    plan: dict[str, Any],
    graph_plan_path: Path,
    graph_plan_sha256: str,
    sleep_plan_sha256: str,
    audit_path: Path,
    append_record: Any,
) -> None:
    """Enforce measured request graph wall without changing task durations."""
    import time

    from serving.runtime import TensorParallelRunner

    if plan.get("coverage", {}).get("strict_ready") is not True:
        raise RuntimeError("sleep graph budget requires a strict-ready plan")
    grouped: dict[str, dict[str, Any]] = {}
    for model in plan.get("timewarp", {}).get("graph_models", []):
        features = model.get("features")
        if not isinstance(features, dict) or features.get("program") != "target":
            continue
        if model.get("duration_source") != "request_graph_wall_median":
            raise RuntimeError("sleep graph budget requires measured request graph wall")
        if int(model.get("timing_sample_count", 0)) < 3 or not model.get("duration_evidence"):
            raise RuntimeError("sleep graph budget has insufficient timing evidence")
        child = str(model.get("program", ""))
        if child not in {"model_fwd", "packed_greedy_fwd"}:
            raise RuntimeError(f"unsupported request graph component {child!r}")
        key = json.dumps(features, sort_keys=True, separators=(",", ":"))
        group = grouped.setdefault(
            key,
            {"features": dict(features), "components": {}, "duration_us": 0.0},
        )
        if child in group["components"]:
            raise RuntimeError(f"duplicate sleep graph component {child} for {features}")
        duration_us = float(model["duration_us"])
        if not math.isfinite(duration_us) or duration_us <= 0:
            raise RuntimeError("sleep graph budget duration must be finite and positive")
        group["components"][child] = duration_us
        group["duration_us"] += duration_us
    if not grouped:
        raise RuntimeError("sleep graph budget has no request graph models")
    for group in grouped.values():
        if set(group["components"]) != {"model_fwd", "packed_greedy_fwd"}:
            raise RuntimeError(
                f"sleep graph budget is incomplete for {group['features']}: "
                f"{sorted(group['components'])}"
            )

    def graph_features(runner, kind, slots, sequences, positions):
        raw = _model_features(runner, kind, slots, sequences, positions)
        signature = raw.get("slot_signature")
        if not isinstance(signature, list) or not signature:
            raise RuntimeError("sleep graph budget requires an ordered slot signature")
        first = signature[0]
        tokens = int(first.get("token_count", -1))
        position = int(first.get("position", -1))
        phase = first.get("phase")
        for index, row in enumerate(signature):
            if (
                row.get("slot_index") != index
                or row.get("state_slot") != index
                or row.get("phase") != phase
                or int(row.get("token_count", -1)) != tokens
                or int(row.get("position", -1)) != position
                or int(row.get("end_position", -1)) != position + tokens
                or row.get("sampling") != raw.get("sampling")
            ):
                raise RuntimeError(
                    "sleep graph budget only supports homogeneous dense-zero-based shapes"
                )
        return {
            "program": kind,
            "tp_world_size": raw["tp_world_size"],
            "mtp_tokens": raw["mtp_tokens"],
            "prefix_cache": raw["prefix_cache"],
            "sampling": raw["sampling"],
            "phase": raw["phase"],
            "request_bucket": raw["request_bucket"],
            "effective_batch": raw["effective_batch"],
            "decision_rows": raw["decision_rows"],
            "prefill_chunk_limit": raw["prefill_chunk_limit"],
            "bqp_query_tokens": tokens,
            "bqp_position": position,
        }

    original_execute = TensorParallelRunner._execute_model

    def execute_model(self, kind, slots, sequences, positions, *args, **kwargs):
        requested = graph_features(self, kind, slots, sequences, positions)
        key = json.dumps(requested, sort_keys=True, separators=(",", ":"))
        model = grouped.get(key)
        if model is None:
            raise RuntimeError(
                f"sleep graph budget has no exact model for {requested}; "
                f"available={[item['features'] for item in grouped.values()]}"
            )
        started_ns = time.perf_counter_ns()
        result = original_execute(self, kind, slots, sequences, positions, *args, **kwargs)
        target_ns = round(float(model["duration_us"]) * 1000.0)
        elapsed_ns = time.perf_counter_ns() - started_ns
        wait_ns = max(0, target_ns - elapsed_ns)
        if wait_ns:
            time.sleep(wait_ns / 1e9)
        observed_ns = time.perf_counter_ns() - started_ns
        append_record(
            audit_path,
            {
                "event": "sleep_graph_budget",
                "requested_features": requested,
                "target_us": target_ns / 1000.0,
                "task_graph_elapsed_us": elapsed_ns / 1000.0,
                "waited_us": wait_ns / 1000.0,
                "observed_us": observed_ns / 1000.0,
                "components_us": model["components"],
                "graph_plan": str(graph_plan_path),
                "graph_plan_sha256": graph_plan_sha256,
                "sleep_plan_sha256": sleep_plan_sha256,
            },
        )
        return result

    TensorParallelRunner._execute_model = execute_model


def project_runtime_features(requested: dict[str, Any]) -> dict[str, Any]:
    """Project homogeneous dense slots; retain complete ragged identity."""
    signature = requested.get("slot_signature")
    if not isinstance(signature, list) or not signature:
        return requested
    first = signature[0]
    required = {
        "phase", "token_count", "position", "end_position",
        "completes_prefill", "sampling", "state_slot",
    }
    if any(not isinstance(row, dict) or not required.issubset(row) for row in signature):
        return requested
    phase = first["phase"]
    tokens = first["token_count"]
    position = first["position"]
    completes = first["completes_prefill"]
    sampling = first["sampling"]
    if any(
        row["phase"] != phase
        or row["token_count"] != tokens
        or row["position"] != position
        or row["end_position"] != position + tokens
        or row["completes_prefill"] != completes
        or row["sampling"] != sampling
        or row["slot_index"] != index
        or row["state_slot"] != index
        for index, row in enumerate(signature)
    ):
        return requested
    projected = {
        name: requested[name]
        for name in (
            "program", "tp_world_size", "mtp_tokens", "prefix_cache",
            "sampling", "phase", "request_bucket", "effective_batch",
            "decision_rows", "prefill_chunk_limit",
        )
        if name in requested
    }
    projected.update({
        "shape_kind": "homogeneous",
        "tokens_per_slot": int(tokens),
        "position": int(position),
        "kv_block_count": (int(position) + int(tokens) + 127) // 128,
        "completes_prefill": bool(completes),
        "state_slot_layout": "dense_zero_based",
    })
    return projected


def normalize_sleep_features(
    child_program: str, features: dict[str, Any]
) -> dict[str, Any]:
    """Use the same clone identity for profiled and live dispatch features."""
    if child_program == "zero_state":
        return dict(features)
    projected = project_runtime_features(features)
    if projected.get("shape_kind") == "homogeneous":
        projected.pop("completes_prefill", None)
    return projected


def _materialize_mutable_artifact(program: Any) -> Path:
    with _ARTIFACT_MATERIALIZE_LOCK:
        artifact_runtime = vars(program).get("_artifact_runtime")
        if artifact_runtime is None:
            return Path(program.output_dir)
        run_root = Path(artifact_runtime.run_directory).resolve()
        run_root.mkdir(parents=True, exist_ok=True)
        key_prefix = artifact_runtime.handle.key.digest[:16]
        run_directory = Path(tempfile.mkdtemp(
            prefix=f"simulator-materialized-{key_prefix}-",
            dir=run_root,
        ))
        artifact_runtime.handle.materialize(run_directory)
        program._output_dir = run_directory
        program._artifact_runtime = None
        return run_directory


def install_sleep_dispatch(
    *,
    models: dict[str, dict[int, dict[str, Any]]],
    audit_path: Path,
    plan_sha256: str,
    assembly_context: Any,
    feature_program_keys: dict[str, list[str]],
    feature_program_values: dict[str, list[dict[str, Any]]],
    feature_program_variant_objects: dict[int, dict[str, Any]],
    normalize_features: Any,
    feature_key: Any,
    select_features: Any,
    append_record: Any,
    program_from_path: Any = None,
    error_type: type[Exception] = RuntimeError,
) -> None:
    """Install strict feature dispatch for the standalone distributed runner."""
    del program_from_path, error_type
    import atexit
    import copy
    import threading

    from pypto.runtime import device_runner, distributed_runner
    from serving.runtime import TensorParallelRunner

    dispatch_audit_records: list[dict[str, Any]] = []
    dispatch_audit_lock = threading.Lock()

    def buffer_dispatch_audit(record: dict[str, Any]) -> None:
        with dispatch_audit_lock:
            dispatch_audit_records.append(record)

    def flush_dispatch_audit() -> None:
        with dispatch_audit_lock:
            records = list(dispatch_audit_records)
            dispatch_audit_records.clear()
        for record in records:
            append_record(audit_path, record)

    atexit.register(flush_dispatch_audit)

    def select_runtime_features(variants, requested):
        return select_features(
            variants, normalize_sleep_features("model_fwd", requested)
        )

    for child_program, entries in models.items():
        values: list[dict[str, Any]] = []
        for entry in entries.values():
            sources = list(entry.get("rank_variants", [])) or [entry]
            for source in sources:
                for variant in source.get("feature_variants", []):
                    features = normalize_features(
                        child_program, dict(variant.get("features", {}))
                    )
                    if features and features not in values:
                        values.append(features)
        if values:
            feature_program_values[child_program] = values
            feature_program_keys[child_program] = [feature_key(value) for value in values]

    original_assemble = distributed_runner._assemble_chip_callables
    sleep_compile = device_runner._compile_and_assemble
    native_compile = getattr(
        sleep_compile, "_pypto_original_compile_and_assemble", None
    )
    compile_switch_lock = threading.Lock()

    def assemble_program(compiled):
        _materialize_mutable_artifact(compiled)
        previous = getattr(assembly_context, "key", None)
        assembly_context.key = getattr(compiled, "_pypto_sleep_feature_key", None)
        try:
            if parent_feature_values(compiled):
                return original_assemble(compiled)
            if native_compile is None:
                raise RuntimeError(
                    f"standalone auxiliary program lacks a native compile bridge: {compiled!r}"
                )
            with compile_switch_lock:
                device_runner._compile_and_assemble = native_compile
                try:
                    return original_assemble(compiled)
                finally:
                    device_runner._compile_and_assemble = sleep_compile
        finally:
            assembly_context.key = previous

    distributed_runner._assemble_chip_callables = assemble_program

    original_worker_init = distributed_runner.DistributedWorker.__init__

    def parent_feature_values(program: Any) -> list[dict[str, Any]]:
        children = {
            child.name
            for child in (Path(program.output_dir) / "next_levels").glob("*")
            if child.is_dir() and (child / "kernel_config.py").is_file()
        }
        applicable = [feature_program_values[name] for name in sorted(children) if name in feature_program_values]
        if not applicable:
            return []
        first = {feature_key(value): value for value in applicable[0]}
        common = set(first)
        for values in applicable[1:]:
            common &= {feature_key(value) for value in values}
        if not common:
            raise RuntimeError(
                f"standalone child programs have no common feature coordinate: {sorted(children)}"
            )
        return [first[key] for key in sorted(common)]

    def worker_init(self, compiled, *args, **kwargs):
        programs = list(compiled) if isinstance(compiled, (list, tuple)) else [compiled]
        expanded = []
        for program in programs:
            expanded.append(program)
            variants: dict[str, Any] = {}
            for features in parent_feature_values(program):
                key = feature_key(features)
                clone = copy.copy(program)
                clone._pypto_sleep_feature_key = key
                variants[key] = clone
                expanded.append(clone)
            if variants:
                feature_program_variant_objects[id(program)] = variants
        return original_worker_init(self, expanded, *args, **kwargs)

    distributed_runner.DistributedWorker.__init__ = worker_init

    original_compile = TensorParallelRunner.compile_programs
    original_execute = TensorParallelRunner._execute_model

    def compile_programs(self):
        programs = original_compile(self)
        _label_runner_programs(self)
        return programs

    def execute_model(self, kind, slots, sequences, positions, *args, **kwargs):
        program = self.programs[kind]
        variants = parent_feature_values(program)
        if not variants:
            return original_execute(self, kind, slots, sequences, positions, *args, **kwargs)
        requested = _model_features(self, kind, slots, sequences, positions)
        selected, selection_kind = select_runtime_features(variants, requested)
        if selected is None:
            raise RuntimeError(
                f"standalone sleep feature dispatch failed for {kind}: "
                f"reason={selection_kind}, requested={requested}, variants={variants}"
            )
        selected_program = feature_program_variant_objects.get(id(program), {}).get(
            feature_key(selected)
        )
        if selected_program is None:
            raise RuntimeError(
                f"standalone sleep compiled clone is unavailable for {kind}: {selected}"
            )
        buffer_dispatch_audit(
            {
                "event": "sleep_feature_dispatch",
                "program": kind,
                "plan_sha256": plan_sha256,
                "requested_features": requested,
                "selected_features": selected,
                "selection_kind": selection_kind,
            },
        )
        self.programs[kind] = selected_program
        try:
            return original_execute(self, kind, slots, sequences, positions, *args, **kwargs)
        finally:
            self.programs[kind] = program

    TensorParallelRunner.compile_programs = compile_programs
    TensorParallelRunner._execute_model = execute_model

    original_worker_call = TensorParallelRunner._worker_call

    def worker_call(self, method, *args, **kwargs):
        if method == "run" and args:
            program = _program_name(args[0])
            if program == "zero":
                variants = parent_feature_values(args[0])
                requested = _aux_features(program)
                selected, selection_kind = select_features(variants, requested)
                selected_program = feature_program_variant_objects.get(id(args[0]), {}).get(
                    feature_key(selected) if selected is not None else ""
                )
                if selected is None or selected_program is None:
                    raise RuntimeError(
                        f"standalone sleep auxiliary dispatch failed for {program}: "
                        f"reason={selection_kind}, requested={requested}, variants={variants}"
                    )
                buffer_dispatch_audit(
                    {
                        "event": "sleep_feature_dispatch",
                        "program": program,
                        "plan_sha256": plan_sha256,
                        "requested_features": requested,
                        "selected_features": selected,
                        "selection_kind": selection_kind,
                    },
                )
                return original_worker_call(
                    self, method, selected_program, *args[1:], **kwargs
                )
            if program not in {"target", "draft"}:
                if plan.get("coverage", {}).get("strict_ready", False):
                    raise RuntimeError(
                        f"strict standalone sleep plan reached unmodeled auxiliary program: {program}"
                    )
                buffer_dispatch_audit(
                    {
                        "event": "standalone_auxiliary_bypass",
                        "program": program,
                        "plan_sha256": plan_sha256,
                        "reason": "diagnostic_unmodeled_virtual_state_lifecycle",
                    },
                )
                return None
        return original_worker_call(self, method, *args, **kwargs)

    TensorParallelRunner._worker_call = worker_call


def install_profile(
    *,
    root: Path,
    level: int,
    selected_programs: set[str],
    capture_dispatches: dict[str, int],
    bypassed_programs: set[str],
) -> None:
    global _PROFILE_INSTALLED
    if _PROFILE_INSTALLED:
        return
    if selected_programs & bypassed_programs:
        raise RuntimeError("standalone profile selected and bypassed programs overlap")
    root.mkdir(parents=True, exist_ok=True)
    build_root = root / "build"
    build_root.mkdir(parents=True, exist_ok=True)
    os.environ["PYPTO_PROG_BUILD_DIR"] = str(build_root)
    os.environ["PYPTO_CACHE"] = "0"

    try:
        from serving.runtime import TensorParallelRunner
    except ModuleNotFoundError as error:
        # The profile bootstrap is inherited by the outer workload launcher too.
        # That process has no serving package; the actual server child installs
        # the hook again after run.sh enters the standalone repository.
        if error.name == "serving":
            return
        raise

    original_compile = TensorParallelRunner.compile_programs
    original_execute = TensorParallelRunner._execute_model
    original_worker_call = TensorParallelRunner._worker_call
    dispatch_counts: dict[str, int] = {}
    dispatch_log = root / "standalone_dispatches.jsonl"

    def compile_programs(self):
        result = original_compile(self)
        _label_runner_programs(self)
        return result

    def execute_model(self, kind, slots, sequences, positions, previous=None, snapshot_mode=0):
        previous_features = getattr(self, "_pypto_simulator_features", None)
        self._pypto_simulator_features = _model_features(self, kind, slots, sequences, positions)
        try:
            return original_execute(self, kind, slots, sequences, positions, previous, snapshot_mode)
        finally:
            self._pypto_simulator_features = previous_features

    def worker_call(self, method, *args, **kwargs):
        if method not in {"run", "submit"} or not args:
            return original_worker_call(self, method, *args, **kwargs)
        program_obj = args[0]
        program = _program_name(program_obj)
        dispatch_counts[program] = dispatch_counts.get(program, 0) + 1
        ordinal = dispatch_counts[program]
        features = dict(getattr(self, "_pypto_simulator_features", None) or _aux_features(program))
        should_capture = False
        if capture_dispatches:
            should_capture = capture_dispatches.get(program) == ordinal
        elif selected_programs:
            should_capture = program in selected_programs
        else:
            should_capture = program not in bypassed_programs
        if program in bypassed_programs:
            raise RuntimeError(f"standalone profile cannot bypass real lifecycle program {program}")
        before = _capture_dirs(program_obj)
        call_kwargs = dict(kwargs)
        if should_capture:
            base = call_kwargs.get("config") or self.runconfig
            call_kwargs["config"] = dataclasses.replace(
                base,
                enable_chip_swimlane=level,
                enable_dep_gen=False,
                save_kernels=True,
                save_kernels_dir=str(Path(program_obj.output_dir)),
            )
        started = time.monotonic_ns()
        result = original_worker_call(self, method, *args, **call_kwargs)
        ended = time.monotonic_ns()
        after = _capture_dirs(program_obj)
        new_captures = after - before if should_capture else set()
        if should_capture and not new_captures:
            raise RuntimeError(f"profile dispatch produced no DFX capture: {program}#{ordinal}")
        _write_capture_identity(new_captures, program, ordinal, features, Path(program_obj.output_dir))
        _append_json(
            dispatch_log,
            {
                "schema_version": 1,
                "program": program,
                "dispatch_ordinal": ordinal,
                "captured": should_capture,
                "features": features,
                "wall_duration_us": (ended - started) / 1000.0,
                "capture_dirs": [str(path) for path in sorted(new_captures)],
            },
        )
        return result

    TensorParallelRunner.compile_programs = compile_programs
    TensorParallelRunner._execute_model = execute_model
    TensorParallelRunner._worker_call = worker_call
    _PROFILE_INSTALLED = True
