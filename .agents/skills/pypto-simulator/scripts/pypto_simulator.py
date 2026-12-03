#!/usr/bin/env python3
"""Generate, inspect, and launch strict PyPTO simulation bundles."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SLEEP_LAUNCHER = ROOT / "pypto-emulate" / "scripts" / "run_sleep_a2a3_impl.py"
TIMEWARP_LAUNCHER = ROOT / "pypto-timewarp" / "scripts" / "run_timewarp_simulator.py"
REQUIRED_STAGES = (
    "inspect",
    "matrix",
    "profile",
    "export",
    "fit",
    "model-validation",
    "memory",
    "reachability",
    "sleep-plan",
    "timewarp-plan",
    "traffic-validation",
    "acceptance",
)
REQUIRED_DEPENDENCIES = {
    "inspect": set(),
    "matrix": {"inspect"},
    "profile": {"matrix"},
    "export": {"profile"},
    "fit": {"export"},
    "model-validation": {"fit"},
    "memory": {"inspect"},
    "reachability": {"profile"},
    "sleep-plan": {"model-validation", "memory", "reachability"},
    "timewarp-plan": {"sleep-plan"},
    "traffic-validation": {"sleep-plan", "timewarp-plan"},
    "acceptance": {"traffic-validation"},
}


class WorkflowError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkflowError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise WorkflowError(f"JSON root must be an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise WorkflowError(f"required artifact is missing: {resolved}")
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load_adapter(path: Path) -> ModuleType:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise WorkflowError(f"adapter does not exist: {resolved}")
    spec = importlib.util.spec_from_file_location("pypto_simulation_bundle_adapter", resolved)
    if spec is None or spec.loader is None:
        raise WorkflowError(f"cannot load adapter: {resolved}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # noqa: BLE001
        raise WorkflowError(f"cannot execute adapter {resolved}: {error}") from error
    return module


def inspect_adapter(path: Path) -> dict[str, Any]:
    module = _load_adapter(path)
    provider = getattr(module, "simulation_metadata", None)
    if not callable(provider):
        raise WorkflowError("adapter must define simulation_metadata() for automation")
    metadata = provider()
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise WorkflowError("adapter simulation_metadata() must return a schema-v1 object")
    for field in ("model", "programs", "support_domain", "metrics"):
        if field not in metadata:
            raise WorkflowError(f"adapter simulation metadata is missing {field}")
    return metadata


def _validate_plan(path: Path, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = _read_json(path)
    if plan.get("schema_version") != 1:
        raise WorkflowError(f"{mode} plan must use schema_version 1")
    if plan.get("backend") != "a2a3" or plan.get("execution_mode") != mode:
        raise WorkflowError(f"{mode} plan has the wrong backend or execution mode")
    coverage = plan.get("coverage")
    if not isinstance(coverage, dict) or coverage.get("strict_ready") is not True:
        raise WorkflowError(f"{mode} plan is not strict-ready")
    if coverage.get("fail_closed_callable_ids") or coverage.get("unmodeled_execution"):
        raise WorkflowError(f"{mode} plan contains unresolved execution coverage")
    model = plan.get("model")
    if not isinstance(model, dict) or not model.get("model_id"):
        raise WorkflowError(f"{mode} plan has no model identity")
    return plan, model


def build_bundle(
    *,
    output: Path,
    sleep_plan: Path,
    timewarp_plan: Path,
    memory_profile: Path,
    adapter: Path,
    acceptance: Path,
    serving_command: list[str],
    serving_cwd: Path | None,
    serving_env: dict[str, str],
    runtime: dict[str, Any],
    allow_unaccepted: bool,
    traffic_contract: Path | None = None,
    traffic_evidence: Path | None = None,
) -> Path:
    output = output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise WorkflowError(f"refusing non-empty bundle directory: {output}")
    if not serving_command or any(not isinstance(item, str) or not item for item in serving_command):
        raise WorkflowError("bundle requires a non-empty serving command array")

    sleep, sleep_model = _validate_plan(sleep_plan, "sleep")
    timewarp, timewarp_model = _validate_plan(timewarp_plan, "timewarp")
    if sleep_model != timewarp_model:
        raise WorkflowError("sleep and timewarp model identities differ")
    if timewarp.get("timewarp", {}).get("sleep_oracle_required") is not True:
        raise WorkflowError("timewarp plan is not bound to a sleep oracle")
    sleep_graph_model_artifact = runtime.get("sleep_graph_model_artifact")
    if sleep_graph_model_artifact not in (None, "timewarp_plan"):
        raise WorkflowError(
            "runtime sleep_graph_model_artifact must be timewarp_plan when enabled"
        )

    memory = _read_json(memory_profile)
    if memory.get("schema_version") != 1 or memory.get("strict_ready") is not True:
        raise WorkflowError("memory profile is not strict-ready schema-v1 evidence")
    if not isinstance(memory.get("support_domain"), dict):
        raise WorkflowError("memory profile has no support domain")

    acceptance_data = _read_json(acceptance)
    accepted = (
        acceptance_data.get("evidence_eligible") is True
        and str(acceptance_data.get("status", "")).startswith("pass")
    )
    if not accepted and not allow_unaccepted:
        raise WorkflowError("acceptance report did not pass; use diagnostic override explicitly")

    adapter_metadata = inspect_adapter(adapter)
    declared_model = adapter_metadata["model"]
    if declared_model != sleep_model:
        raise WorkflowError(
            f"adapter model identity {declared_model!r} differs from plan {sleep_model!r}"
        )
    adapter_domain = adapter_metadata["support_domain"]
    memory_domain = memory["support_domain"]
    shared_domain = set(adapter_domain) & set(memory_domain)
    mismatched_domain = {
        key: (adapter_domain[key], memory_domain[key])
        for key in shared_domain
        if adapter_domain[key] != memory_domain[key]
    }
    if mismatched_domain:
        raise WorkflowError(f"adapter and memory support domains differ: {mismatched_domain}")

    if (traffic_contract is None) != (traffic_evidence is None):
        raise WorkflowError("traffic contract and traffic evidence must be supplied together")
    traffic_binding = None
    if traffic_contract is not None and traffic_evidence is not None:
        contract_data = _read_json(traffic_contract)
        evidence_data = _read_json(traffic_evidence)
        if (
            contract_data.get("schema_version") != 1
            or contract_data.get("kind") != "pypto_workload_contract"
        ):
            raise WorkflowError("traffic contract is not a schema-v1 workload contract")
        if (
            evidence_data.get("schema_version") != 1
            or evidence_data.get("kind") != "pypto_traffic_evidence"
            or evidence_data.get("status") != "accepted"
            or evidence_data.get("evidence_eligible") is not True
            or evidence_data.get("allow_extrapolation") is not False
        ):
            raise WorkflowError("traffic evidence is not strict accepted exact evidence")
        native_runs = evidence_data.get("native_runs")
        scheduler_features = evidence_data.get("scheduler_features")
        if not isinstance(native_runs, list) or len(native_runs) < 3:
            raise WorkflowError("traffic evidence requires three independent native runs")
        run_ids = {
            run.get("id")
            for run in native_runs
            if isinstance(run, dict)
            and isinstance(run.get("id"), str)
            and run.get("lease_clean") is True
            and run.get("exact_completion") is True
            and isinstance(run.get("workload_sha256"), str)
        }
        if len(run_ids) != len(native_runs):
            raise WorkflowError("traffic evidence native runs are not unique, clean, and exact")
        if not isinstance(scheduler_features, list) or not scheduler_features:
            raise WorkflowError("traffic evidence has no scheduler features")
        for feature in scheduler_features:
            sources = feature.get("source_run_ids") if isinstance(feature, dict) else None
            if (
                not isinstance(feature, dict)
                or not isinstance(feature.get("feature"), dict)
                or not isinstance(sources, list)
                or len(set(sources)) < 3
                or not set(sources) <= run_ids
            ):
                raise WorkflowError(
                    "traffic evidence scheduler feature lacks three source native runs"
                )
        for field in ("workload_contract_sha256", "manifest_sha256"):
            if evidence_data.get(field) != contract_data.get(field):
                raise WorkflowError(f"traffic evidence {field} does not match its contract")
        traffic_binding = {
            "workload_contract_sha256": contract_data["workload_contract_sha256"],
            "manifest_sha256": contract_data["manifest_sha256"],
            "native_run_count": len(native_runs),
            "scheduler_feature_count": len(scheduler_features),
        }

    output.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "sleep_plan": _file_record(sleep_plan),
        "timewarp_plan": _file_record(timewarp_plan),
        "memory_profile": _file_record(memory_profile),
        "adapter": _file_record(adapter),
        "acceptance": _file_record(acceptance),
    }
    if traffic_contract is not None and traffic_evidence is not None:
        artifacts["traffic_contract"] = _file_record(traffic_contract)
        artifacts["traffic_evidence"] = _file_record(traffic_evidence)
    bundle = {
        "schema_version": 1,
        "kind": "pypto_simulation_bundle",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strict_ready": bool(accepted),
        "model": sleep_model,
        "support_domain": adapter_domain,
        "memory_support_domain": memory_domain,
        "adapter_metadata": adapter_metadata,
        "artifacts": artifacts,
        "traffic": traffic_binding,
        "acceptance": {
            "accepted": accepted,
            "status": acceptance_data.get("status"),
            "formal_cann_9_acceptance": acceptance_data.get("formal_cann_9_acceptance"),
        },
        "serving": {
            "command": serving_command,
            "cwd": str(serving_cwd.expanduser().resolve()) if serving_cwd else None,
            "env": serving_env,
        },
        "runtime": runtime,
        "metrics_contract": adapter_metadata["metrics"],
    }
    bundle_path = output / "simulation_bundle.json"
    _write_json(bundle_path, bundle)
    return bundle_path


def _resolve_artifact(bundle: dict[str, Any], name: str, verify: bool = True) -> Path:
    record = bundle.get("artifacts", {}).get(name)
    if not isinstance(record, dict):
        raise WorkflowError(f"bundle is missing artifact {name}")
    path = Path(str(record.get("path", ""))).expanduser().resolve()
    if not path.is_file():
        raise WorkflowError(f"bundle artifact is missing: {name}: {path}")
    if verify:
        expected_size = int(record.get("bytes", -1))
        if path.stat().st_size != expected_size or _sha256(path) != record.get("sha256"):
            raise WorkflowError(f"bundle artifact drift detected: {name}: {path}")
    return path


def load_bundle(path: Path, *, verify: bool = True) -> dict[str, Any]:
    bundle = _read_json(path.expanduser().resolve())
    if bundle.get("schema_version") != 1 or bundle.get("kind") != "pypto_simulation_bundle":
        raise WorkflowError("not a schema-v1 PyPTO simulation bundle")
    if bundle.get("strict_ready") is not True:
        raise WorkflowError("simulation bundle is not accepted and strict-ready")
    for name in ("sleep_plan", "timewarp_plan", "memory_profile", "adapter", "acceptance"):
        _resolve_artifact(bundle, name, verify=verify)
    traffic = bundle.get("traffic")
    if traffic is not None:
        if not isinstance(traffic, dict):
            raise WorkflowError("bundle traffic binding is invalid")
        _resolve_artifact(bundle, "traffic_contract", verify=verify)
        _resolve_artifact(bundle, "traffic_evidence", verify=verify)
    return bundle


def launch_bundle(
    *,
    bundle_path: Path,
    mode: str,
    output: Path,
    command_override: list[str],
    dry_run: bool,
    verify: bool,
) -> int:
    bundle = load_bundle(bundle_path, verify=verify)
    output = output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise WorkflowError(f"refusing non-empty launch output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    serving = bundle.get("serving", {})
    command = command_override or list(serving.get("command", []))
    if not command:
        raise WorkflowError("bundle and launch command are both empty")

    adapter = _resolve_artifact(bundle, "adapter", verify=False)
    memory = _resolve_artifact(bundle, "memory_profile", verify=False)
    env = os.environ.copy()
    env.update({str(key): str(value) for key, value in serving.get("env", {}).items()})
    env["PYPTO_MODEL_ADAPTER_PATH"] = str(adapter)
    env["PYPTO_SIMULATION_BUNDLE"] = str(bundle_path.expanduser().resolve())
    if bundle.get("traffic") is not None:
        env["PYPTO_TRAFFIC_CONTRACT"] = str(
            _resolve_artifact(bundle, "traffic_contract", verify=False)
        )
        env["PYPTO_TRAFFIC_EVIDENCE"] = str(
            _resolve_artifact(bundle, "traffic_evidence", verify=False)
        )
    env["PYPTO_SIMULATION_MODE"] = mode
    runtime = bundle.get("runtime", {})

    if mode == "sleep":
        plan = _resolve_artifact(bundle, "sleep_plan", verify=False)
        launcher = [
            sys.executable,
            str(SLEEP_LAUNCHER),
            "--plan",
            str(plan),
            "--audit",
            str(output / "audit.jsonl"),
            "--memory-profile",
            str(memory),
            "--memory-audit",
            str(output / "memory-audit.jsonl"),
        ]
        if runtime.get("sleep_graph_model_artifact") == "timewarp_plan":
            launcher.extend(
                [
                    "--graph-model-plan",
                    str(_resolve_artifact(bundle, "timewarp_plan", verify=False)),
                ]
            )
    else:
        plan = _resolve_artifact(bundle, "timewarp_plan", verify=False)
        launcher = [
            sys.executable,
            str(TIMEWARP_LAUNCHER),
            "--plan",
            str(plan),
            "--memory-profile",
            str(memory),
            "--telemetry",
            str(output / "telemetry.jsonl"),
            "--memory-audit",
            str(output / "memory-audit.jsonl"),
            "--trace",
            str(output / "trace.jsonl"),
            "--snapshot",
            str(output / "snapshot.json"),
        ]
        runtime_flags = {
            "python": "--python",
            "ptoas_root": "--ptoas-root",
            "pypto_lib": "--pypto-lib",
            "pypto_cache_dir": "--pypto-cache-dir",
            "pypto_serving": "--pypto-serving",
            "runtime_lib_dir": "--runtime-lib-dir",
            "timeout_s": "--timeout-s",
        }
        for key, flag in runtime_flags.items():
            value = runtime.get(key)
            if value is not None:
                launcher.extend([flag, str(value)])
    full_command = [*launcher, "--", *command]
    run_record = {
        "schema_version": 1,
        "mode": mode,
        "bundle": str(bundle_path.expanduser().resolve()),
        "command": full_command,
        "cwd": serving.get("cwd"),
        "dry_run": dry_run,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output / "launch.json", run_record)
    if dry_run:
        print(shlex.join(full_command))
        return 0
    result = subprocess.run(
        full_command,
        cwd=serving.get("cwd") or None,
        env=env,
        check=False,
    )
    run_record.update(
        {
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "returncode": result.returncode,
        }
    )
    _write_json(output / "launch.json", run_record)
    return result.returncode


def request_bundle(
    *,
    bundle_path: Path,
    base_url: str,
    payload: dict[str, Any],
    output: Path | None,
    timeout: float,
    verify: bool,
) -> dict[str, Any]:
    bundle = load_bundle(bundle_path, verify=verify)
    adapter = _load_adapter(_resolve_artifact(bundle, "adapter", verify=False))
    validator = getattr(adapter, "validate_request_payload", None)
    if not callable(validator):
        raise WorkflowError("adapter has no validate_request_payload() support-domain gate")
    try:
        parameters = inspect.signature(validator).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "support_domain" in parameters:
        validation_error = validator(payload, support_domain=bundle.get("support_domain"))
    else:
        validation_error = validator(payload)
    if validation_error is not None:
        raise WorkflowError(f"request is outside the bundle support domain: {validation_error}")
    contract = bundle.get("metrics_contract")
    if not isinstance(contract, dict) or not contract.get("endpoint"):
        raise WorkflowError("bundle has no request metrics endpoint")
    endpoint = str(contract["endpoint"])
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic_ns()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError) as error:
        raise WorkflowError(f"simulation request failed: {error}") from error
    wall_duration_ms = (time.monotonic_ns() - started) / 1e6
    if not isinstance(value, dict):
        raise WorkflowError("simulation response root is not an object")
    extractor = getattr(adapter, "extract_request_metrics", None)
    if not callable(extractor):
        raise WorkflowError("adapter has no exact extract_request_metrics() contract")
    metrics = extractor(value, wall_duration_ms=wall_duration_ms)
    if not isinstance(metrics, dict):
        raise WorkflowError("adapter request metric extractor returned a non-object")
    for field in ("ttft_ms", "tpot_ms", "e2el_ms", "token_ids", "finish_reason"):
        if field not in metrics:
            raise WorkflowError(f"adapter request metrics are missing {field}")
    result = {
        "schema_version": 1,
        "bundle": str(bundle_path.expanduser().resolve()),
        "url": url,
        "request": payload,
        "response": value,
        "metrics": metrics,
        "client_wall_ms": wall_duration_ms,
    }
    if output is not None:
        resolved = output.expanduser().resolve()
        if resolved.exists():
            raise WorkflowError(f"refusing existing request output: {resolved}")
        _write_json(resolved, result)
    return result


def prune_profiles(root: Path, *, apply: bool) -> dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise WorkflowError(f"profile prune root is not a directory: {root}")
    candidates: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    required = ("chip_swimlane_records.json", "deps.json", "dispatch_identity.json")
    for path in sorted(root.rglob("merged_swimlane_*.json")):
        missing = [name for name in required if not (path.parent / name).is_file()]
        record = {"path": str(path), "bytes": path.stat().st_size}
        if missing:
            record["missing_required_evidence"] = missing
            skipped.append(record)
            continue
        candidates.append(record)
    if apply:
        for record in candidates:
            Path(record["path"]).unlink()
    return {
        "schema_version": 1,
        "root": str(root),
        "applied": apply,
        "files": len(candidates),
        "bytes": sum(int(record["bytes"]) for record in candidates),
        "removed": candidates if apply else [],
        "candidates": [] if apply else candidates,
        "skipped": skipped,
        "policy": "remove only derived merged swimlane visualization when raw swimlane, deps, and dispatch identity coexist",
    }


def _command_digest(stage: dict[str, Any], base: Path) -> str:
    normalized = {
        "command": stage.get("command"),
        "cwd": str((base / stage["cwd"]).resolve()) if stage.get("cwd") else None,
        "env": stage.get("env", {}),
        "outputs": stage.get("outputs", []),
    }
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode("utf-8")).hexdigest()


def _stage_outputs(stage: dict[str, Any], base: Path) -> list[Path]:
    values = stage.get("outputs")
    if not isinstance(values, list) or not values:
        raise WorkflowError(f"stage {stage.get('name')!r} requires non-empty outputs")
    return [(base / str(value)).resolve() for value in values]


def run_workflow(config_path: Path, *, output: Path, resume: bool, dry_run: bool) -> Path:
    config_path = config_path.expanduser().resolve()
    config = _read_json(config_path)
    if config.get("schema_version") != 2:
        raise WorkflowError("workflow must use schema_version 2")
    stages = config.get("stages")
    if not isinstance(stages, list):
        raise WorkflowError("workflow stages must be an array")
    names = [stage.get("name") for stage in stages if isinstance(stage, dict)]
    if len(names) != len(stages) or len(names) != len(set(names)):
        raise WorkflowError("workflow stage names must be unique strings")
    missing = [name for name in REQUIRED_STAGES if name not in names]
    if missing:
        raise WorkflowError(f"workflow is missing required stages: {missing}")
    dependency_map: dict[str, set[str]] = {}
    for stage in stages:
        dependencies = stage.get("depends_on", [])
        if not isinstance(dependencies, list) or any(dep not in names for dep in dependencies):
            raise WorkflowError(f"stage {stage['name']} has invalid dependencies")
        dependency_map[str(stage["name"])] = {str(dep) for dep in dependencies}

    def ancestors(name: str, visiting: set[str] | None = None) -> set[str]:
        visiting = set() if visiting is None else visiting
        if name in visiting:
            raise WorkflowError(f"workflow dependency cycle reaches {name}")
        result: set[str] = set()
        for dependency in dependency_map[name]:
            result.add(dependency)
            result.update(ancestors(dependency, {*visiting, name}))
        return result

    for name, required_dependencies in REQUIRED_DEPENDENCIES.items():
        if not required_dependencies.issubset(ancestors(name)):
            raise WorkflowError(
                f"stage {name} must transitively depend on {sorted(required_dependencies)}"
            )

    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "workflow_state.json"
    state = _read_json(state_path) if resume and state_path.exists() else {
        "schema_version": 2,
        "config": str(config_path),
        "stages": {},
    }
    completed: set[str] = set()
    rerun_stages: set[str] = set()
    base = config_path.parent
    for stage in stages:
        name = str(stage["name"])
        dependencies = stage.get("depends_on", [])
        if any(dep not in completed for dep in dependencies):
            raise WorkflowError(f"stage {name} dependencies must run before the stage")
        command = stage.get("command")
        if not isinstance(command, list) or not command or any(not isinstance(v, str) for v in command):
            raise WorkflowError(f"stage {name} command must be a non-empty string array")
        outputs = _stage_outputs(stage, base)
        digest = _command_digest(stage, base)
        previous = state["stages"].get(name, {})
        previous_output_hashes = previous.get("output_sha256", {})
        outputs_match = all(path.exists() for path in outputs)
        if outputs_match:
            for path in outputs:
                if path.is_file():
                    expected = previous_output_hashes.get(str(path))
                    if not expected or _sha256(path) != expected:
                        outputs_match = False
                        break
        can_resume = (
            resume
            and previous.get("status") == "completed"
            and previous.get("command_sha256") == digest
            and outputs_match
            and not (set(dependencies) & rerun_stages)
        )
        if can_resume:
            completed.add(name)
            continue
        rerun_stages.add(name)
        if dry_run:
            print(f"[{name}] {shlex.join(command)}")
            completed.add(name)
            continue
        environment = os.environ.copy()
        environment.update({str(k): str(v) for k, v in stage.get("env", {}).items()})
        cwd = (base / stage["cwd"]).resolve() if stage.get("cwd") else base
        record = {
            "status": "running",
            "command": command,
            "command_sha256": digest,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        state["stages"][name] = record
        _write_json(state_path, state)
        log_path = output / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                cwd=cwd,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        record.update(
            {
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "returncode": result.returncode,
                "status": "completed" if result.returncode == 0 else "failed",
                "log": str(log_path),
            }
        )
        _write_json(state_path, state)
        if result.returncode != 0:
            raise WorkflowError(f"stage {name} failed with return code {result.returncode}")
        missing_outputs = [str(path) for path in outputs if not path.exists()]
        if missing_outputs:
            record["status"] = "failed"
            record["missing_outputs"] = missing_outputs
            _write_json(state_path, state)
            raise WorkflowError(f"stage {name} did not produce outputs: {missing_outputs}")
        record["output_sha256"] = {
            str(path): _sha256(path) for path in outputs if path.is_file()
        }
        _write_json(state_path, state)
        completed.add(name)

    if dry_run:
        return output / "simulation_bundle.json"
    bundle_config = config.get("bundle")
    if not isinstance(bundle_config, dict):
        raise WorkflowError("workflow has no bundle configuration")
    existing_bundle = output / "bundle" / "simulation_bundle.json"
    if resume and existing_bundle.is_file():
        load_bundle(existing_bundle, verify=True)
        return existing_bundle
    return build_bundle(
        output=output / "bundle",
        sleep_plan=(base / bundle_config["sleep_plan"]).resolve(),
        timewarp_plan=(base / bundle_config["timewarp_plan"]).resolve(),
        memory_profile=(base / bundle_config["memory_profile"]).resolve(),
        adapter=(base / bundle_config["adapter"]).resolve(),
        acceptance=(base / bundle_config["acceptance"]).resolve(),
        serving_command=list(bundle_config["serving_command"]),
        serving_cwd=(base / bundle_config["serving_cwd"]).resolve()
        if bundle_config.get("serving_cwd")
        else None,
        serving_env={str(k): str(v) for k, v in bundle_config.get("serving_env", {}).items()},
        runtime=dict(bundle_config.get("runtime", {})),
        allow_unaccepted=False,
        traffic_contract=(base / bundle_config["traffic_contract"]).resolve()
        if bundle_config.get("traffic_contract")
        else None,
        traffic_evidence=(base / bundle_config["traffic_evidence"]).resolve()
        if bundle_config.get("traffic_evidence")
        else None,
    )


def _json_argument(value: str, expected: type, name: str) -> Any:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise WorkflowError(f"{name} is not valid JSON: {error}") from error
    if not isinstance(parsed, expected):
        raise WorkflowError(f"{name} must decode to {expected.__name__}")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="inspect adapter automation metadata")
    inspect_parser.add_argument("--adapter", type=Path, required=True)
    inspect_parser.add_argument("--output", type=Path)

    bundle_parser = subparsers.add_parser("bundle", help="assemble a strict simulation bundle")
    bundle_parser.add_argument("--sleep-plan", type=Path, required=True)
    bundle_parser.add_argument("--timewarp-plan", type=Path, required=True)
    bundle_parser.add_argument("--memory-profile", type=Path, required=True)
    bundle_parser.add_argument("--adapter", type=Path, required=True)
    bundle_parser.add_argument("--acceptance", type=Path, required=True)
    bundle_parser.add_argument("--traffic-contract", type=Path)
    bundle_parser.add_argument("--traffic-evidence", type=Path)
    bundle_parser.add_argument("--serving-command-json", required=True)
    bundle_parser.add_argument("--serving-env-json", default="{}")
    bundle_parser.add_argument("--runtime-json", default="{}")
    bundle_parser.add_argument("--serving-cwd", type=Path)
    bundle_parser.add_argument("--output", type=Path, required=True)
    bundle_parser.add_argument("--allow-unaccepted", action="store_true")

    generate_parser = subparsers.add_parser("generate", help="run a resumable generation workflow")
    generate_parser.add_argument("--workflow", type=Path, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--resume", action="store_true")
    generate_parser.add_argument("--dry-run", action="store_true")

    prune_parser = subparsers.add_parser(
        "prune", help="remove redundant profile visualization derivatives"
    )
    prune_parser.add_argument("--root", type=Path, required=True)
    prune_parser.add_argument("--apply", action="store_true")
    prune_parser.add_argument("--report", type=Path)

    request_parser = subparsers.add_parser(
        "request", help="send a request and extract exact bundle-defined latency metrics"
    )
    request_parser.add_argument("--bundle", type=Path, required=True)
    request_parser.add_argument("--base-url", required=True)
    request_parser.add_argument("--payload-json", required=True)
    request_parser.add_argument("--output", type=Path)
    request_parser.add_argument("--timeout", type=float, default=600.0)
    request_parser.add_argument("--no-verify", action="store_true", help="diagnostic only")

    launch_parser = subparsers.add_parser("launch", help="launch serving from a simulation bundle")
    launch_parser.add_argument("--bundle", type=Path, required=True)
    launch_parser.add_argument("--mode", choices=("sleep", "timewarp"), required=True)
    launch_parser.add_argument("--output", type=Path, required=True)
    launch_parser.add_argument("--dry-run", action="store_true")
    launch_parser.add_argument("--no-verify", action="store_true", help="diagnostic only")
    launch_parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.action == "inspect":
            metadata = inspect_adapter(args.adapter)
            if args.output:
                _write_json(args.output.expanduser().resolve(), metadata)
            else:
                print(json.dumps(metadata, indent=2, sort_keys=True))
            return 0
        if args.action == "bundle":
            command = _json_argument(args.serving_command_json, list, "serving command")
            environment = _json_argument(args.serving_env_json, dict, "serving environment")
            runtime = _json_argument(args.runtime_json, dict, "runtime")
            path = build_bundle(
                output=args.output,
                sleep_plan=args.sleep_plan,
                timewarp_plan=args.timewarp_plan,
                memory_profile=args.memory_profile,
                adapter=args.adapter,
                acceptance=args.acceptance,
                serving_command=command,
                serving_cwd=args.serving_cwd,
                serving_env={str(k): str(v) for k, v in environment.items()},
                runtime=runtime,
                allow_unaccepted=args.allow_unaccepted,
                traffic_contract=args.traffic_contract,
                traffic_evidence=args.traffic_evidence,
            )
            print(path)
            return 0
        if args.action == "generate":
            path = run_workflow(
                args.workflow,
                output=args.output,
                resume=args.resume,
                dry_run=args.dry_run,
            )
            print(path)
            return 0
        if args.action == "prune":
            result = prune_profiles(args.root, apply=args.apply)
            if args.report:
                report = args.report.expanduser().resolve()
                if report.exists():
                    raise WorkflowError(f"refusing existing prune report: {report}")
                _write_json(report, result)
            print(
                json.dumps(
                    {
                        "applied": result["applied"],
                        "files": result["files"],
                        "bytes": result["bytes"],
                        "skipped": len(result["skipped"]),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.action == "request":
            if args.timeout <= 0:
                raise WorkflowError("request timeout must be positive")
            payload = _json_argument(args.payload_json, dict, "request payload")
            result = request_bundle(
                bundle_path=args.bundle,
                base_url=args.base_url,
                payload=payload,
                output=args.output,
                timeout=args.timeout,
                verify=not args.no_verify,
            )
            print(json.dumps(result["metrics"], indent=2, sort_keys=True))
            return 0
        command = list(args.command)
        if command and command[0] == "--":
            command = command[1:]
        return launch_bundle(
            bundle_path=args.bundle,
            mode=args.mode,
            output=args.output,
            command_override=command,
            dry_run=args.dry_run,
            verify=not args.no_verify,
        )
    except (KeyError, OSError, TypeError, ValueError, WorkflowError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
