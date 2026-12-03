#!/usr/bin/env python3
"""Run pypto-serving with native per-task DFX collection enabled."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HOOK = Path(__file__).with_name("install_serving_profile_hook.py").resolve()


def _capture_dispatch(value: str) -> tuple[str, int]:
    program, separator, ordinal = value.partition("=")
    try:
        parsed = int(ordinal)
    except ValueError as error:
        raise argparse.ArgumentTypeError("capture dispatch must be PROGRAM=POSITIVE_ORDINAL") from error
    if not separator or not program.strip() or parsed < 1:
        raise argparse.ArgumentTypeError("capture dispatch must be PROGRAM=POSITIVE_ORDINAL")
    return program.strip(), parsed


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument(
        "--npu-device",
        type=int,
        help="legacy single-NPU monitor; prefer repeatable --physical-device",
    )
    parser.add_argument(
        "--physical-device",
        type=int,
        action="append",
        default=[],
        help="physical NPU to preflight and monitor; repeat for TP/DP ranks",
    )
    parser.add_argument(
        "--empty-preflight-seconds",
        type=float,
        default=0.0,
        help="require every monitored physical NPU to remain process-free for this duration",
    )
    parser.add_argument(
        "--empty-preflight-timeout",
        type=float,
        default=0.0,
        help=(
            "fail closed after this many seconds waiting for stable empty devices; "
            "zero waits indefinitely"
        ),
    )
    parser.add_argument("--level", type=int, choices=range(1, 5), default=4)
    parser.add_argument(
        "--topology-contract",
        type=Path,
        help=(
            "required for multi-rank captures; declares each captured program's "
            "rank placement and expected DFX ranks"
        ),
    )
    parser.add_argument(
        "--program",
        action="append",
        default=[],
        help="profile only this L3 program; repeat for more programs",
    )
    parser.add_argument(
        "--capture-dispatch",
        action="append",
        default=[],
        type=_capture_dispatch,
        metavar="PROGRAM=ORDINAL",
        help="profile only one 1-based invocation of a program; repeat for more programs",
    )
    parser.add_argument(
        "--bypass-program",
        action="append",
        default=[],
        help="skip this L3 program during a decode-only diagnostic run",
    )
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    capture_names = [name for name, _ in args.capture_dispatch]
    if len(capture_names) != len(set(capture_names)):
        parser.error("--capture-dispatch program names must be unique")
    if args.program and args.capture_dispatch:
        parser.error("use either --program or --capture-dispatch, not both")
    devices = list(args.physical_device)
    if args.npu_device is not None:
        devices.append(args.npu_device)
    if any(device < 0 for device in devices):
        parser.error("physical NPU IDs must be non-negative")
    if len(devices) != len(set(devices)):
        parser.error("physical NPU IDs must be unique")
    if args.empty_preflight_seconds < 0 or args.empty_preflight_timeout < 0:
        parser.error("physical NPU preflight durations must be non-negative")
    args.physical_devices = devices
    return args, command


def _validate_ptoas_root(environment: dict[str, str]) -> None:
    raw_root = environment.get("PTOAS_ROOT", "").strip()
    if not raw_root:
        return
    root = Path(raw_root).expanduser()
    candidates = (root / "ptoas", root / "ptoas.sh", root / "bin" / "ptoas")
    if any(candidate.is_file() and os.access(candidate, os.X_OK) for candidate in candidates):
        return
    expected = ", ".join(str(candidate) for candidate in candidates)
    raise RuntimeError(
        f"PTOAS_ROOT={raw_root!r} has no executable PTOAS launcher; checked {expected}. "
        "Point PTOAS_ROOT at the extracted PTOAS release directory."
    )


def _npu_environment_sample(device: int) -> dict[str, object]:
    sample: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": device,
    }
    queries = {
        "temperature_c": ("temp", r"NPU Temperature \(C\)\s*:\s*([0-9.]+)"),
        "power_w": ("power", r"NPU Real-time Power\(W\)\s*:\s*([0-9.]+)"),
        "aicore_usage_pct": ("usages", r"Aicore Usage Rate\(%\)\s*:\s*([0-9.]+)"),
        "aivector_usage_pct": ("usages", r"Aivector Usage Rate\(%\)\s*:\s*([0-9.]+)"),
        "npu_usage_pct": ("usages", r"NPU Utilization\(%\)\s*:\s*([0-9.]+)"),
    }
    outputs: dict[str, str] = {}
    for field, (kind, pattern) in queries.items():
        if kind not in outputs:
            result = subprocess.run(
                ["npu-smi", "info", "-t", kind, "-i", str(device)],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                continue
            outputs[kind] = result.stdout
        match = re.search(pattern, outputs[kind])
        if match:
            sample[field] = float(match.group(1))
    return sample


def _environment_summary(samples: list[dict[str, object]]) -> dict[str, object]:
    numeric_fields = (
        "temperature_c",
        "power_w",
        "aicore_usage_pct",
        "aivector_usage_pct",
        "npu_usage_pct",
    )
    summary: dict[str, object] = {"sample_count": len(samples)}
    for field in numeric_fields:
        values = [float(sample[field]) for sample in samples if field in sample]
        if not values:
            continue
        summary[field] = {
            "first": values[0],
            "last": values[-1],
            "min": min(values),
            "max": max(values),
            "mean": statistics.mean(values),
        }
    return summary


def _captured_ranks(program_dir: Path) -> list[int]:
    ranks: set[int] = set()
    for dfx in program_dir.rglob("dfx_outputs"):
        for rank_dir in sorted(dfx.glob("rank*")):
            match = re.fullmatch(r"rank([0-9]+)", rank_dir.name)
            if match is None:
                continue
            captures = [
                dispatch
                for dispatch in rank_dir.glob("d*")
                if (dispatch / "deps.json").is_file()
                and (dispatch / "chip_swimlane_records.json").is_file()
            ]
            if captures:
                ranks.add(int(match.group(1)))
    return sorted(ranks)


def _semantic_program_name(program_dir: Path) -> str:
    sidecars = [program_dir / "dispatch_program.json", *program_dir.glob("next_levels/*/dispatch_program.json")]
    names: set[str] = set()
    for sidecar in sidecars:
        if not sidecar.is_file():
            continue
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        name = str(payload.get("program", "")).strip()
        if not name:
            raise RuntimeError(f"empty semantic program name: {sidecar}")
        names.add(name)
    if len(names) > 1:
        raise RuntimeError(f"program directory has conflicting semantic names: {program_dir}: {sorted(names)}")
    return next(iter(names), program_dir.name)


def _topology_audit(output: Path, contract_path: Path | None) -> dict[str, object]:
    program_records: dict[str, dict[str, object]] = {}
    world_sizes: set[int] = set()
    device_sets: set[tuple[int, ...]] = set()
    for metadata_path in sorted((output / "build").glob("*/distributed_meta.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        distributed = metadata.get("distributed_config")
        if not isinstance(distributed, dict):
            raise RuntimeError(f"missing distributed_config: {metadata_path}")
        raw_devices = distributed.get("device_ids")
        if not isinstance(raw_devices, list) or not raw_devices:
            raise RuntimeError(f"missing distributed device_ids: {metadata_path}")
        devices = tuple(int(device) for device in raw_devices)
        world_sizes.add(len(devices))
        device_sets.add(devices)
        program_dir = metadata_path.parent
        observed = _captured_ranks(program_dir)
        if observed:
            program = _semantic_program_name(program_dir)
            if program in program_records:
                raise RuntimeError(f"multiple captured artifacts claim semantic program {program!r}")
            program_records[program] = {
                "metadata": str(metadata_path.resolve()),
                "artifact_directory": str(program_dir.resolve()),
                "observed_ranks": observed,
            }

    if not world_sizes:
        return {
            "schema_version": 1,
            "supported": False,
            "reason": "no distributed_meta.json artifacts found",
            "programs": program_records,
        }
    if len(world_sizes) != 1 or len(device_sets) != 1:
        return {
            "schema_version": 1,
            "supported": False,
            "reason": "programs disagree on distributed world size or device placement",
            "world_sizes": sorted(world_sizes),
            "device_sets": [list(devices) for devices in sorted(device_sets)],
            "programs": program_records,
        }

    world_size = next(iter(world_sizes))
    devices = next(iter(device_sets))
    base: dict[str, object] = {
        "schema_version": 1,
        "world_size": world_size,
        "devices": list(devices),
        "programs": program_records,
    }
    if not program_records:
        return {
            **base,
            "supported": False,
            "reason": "no complete rank*/d* DFX captures found",
        }
    if world_size == 1:
        return {**base, "supported": True, "contract_required": False}
    if contract_path is None:
        return {
            **base,
            "supported": False,
            "contract_required": True,
            "reason": "multi-rank capture requires --topology-contract",
        }

    contract = json.loads(contract_path.resolve().read_text(encoding="utf-8"))
    if int(contract.get("schema_version", 0)) != 1:
        raise RuntimeError("topology contract schema_version must be 1")
    if int(contract.get("world_size", 0)) != world_size:
        raise RuntimeError(
            f"topology contract world_size={contract.get('world_size')!r} "
            f"does not match compiled world_size={world_size}"
        )
    contracts = contract.get("programs")
    if not isinstance(contracts, dict):
        raise RuntimeError("topology contract programs must be an object")

    errors: list[str] = []
    for program, record in program_records.items():
        declaration = contracts.get(program)
        if not isinstance(declaration, dict):
            errors.append(f"{program}: missing topology declaration")
            continue
        placement = declaration.get("placement")
        if placement not in {"all_ranks", "rank_subset", "leader_only"}:
            errors.append(f"{program}: invalid placement {placement!r}")
            continue
        raw_expected = declaration.get("expected_ranks")
        if not isinstance(raw_expected, list):
            errors.append(f"{program}: expected_ranks must be an array")
            continue
        expected = sorted({int(rank) for rank in raw_expected})
        if not expected or expected[0] < 0 or expected[-1] >= world_size:
            errors.append(f"{program}: expected_ranks outside world_size {world_size}")
            continue
        if placement == "all_ranks" and expected != list(range(world_size)):
            errors.append(f"{program}: all_ranks must declare every rank")
        if placement == "leader_only" and len(expected) != 1:
            errors.append(f"{program}: leader_only must declare exactly one rank")
        observed = list(record["observed_ranks"])
        record.update({"placement": placement, "expected_ranks": expected})
        if observed != expected:
            errors.append(f"{program}: observed ranks {observed} != expected ranks {expected}")

    return {
        **base,
        "supported": not errors,
        "contract_required": True,
        "contract": str(contract_path.resolve()),
        "errors": errors,
        "reason": None if not errors else "rank placement evidence does not satisfy topology contract",
    }


def _npu_processes(device: int) -> list[int]:
    result = subprocess.run(
        ["npu-smi", "info", "-t", "proc-mem", "-i", str(device)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"npu-smi failed for device {device}")
    pattern = re.compile(r"Process id:(\d+)\s+Process name:.*?Process memory\(MB\):\d+")
    return sorted({int(raw_pid) for raw_pid in pattern.findall(result.stdout)})


def _wait_for_empty_devices(
    devices: list[int],
    stability_seconds: float,
    timeout_seconds: float = 0.0,
) -> dict[str, object] | None:
    if not devices or stability_seconds <= 0:
        return None
    started = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    idle_since: float | None = None
    checks = 0
    while True:
        occupied: dict[int, list[int]] = {}
        for device in devices:
            pids = _npu_processes(device)
            if pids:
                occupied[device] = pids
        checks += 1
        now = time.monotonic()
        if timeout_seconds and now - started_monotonic >= timeout_seconds:
            raise RuntimeError(
                "timed out waiting for stable empty physical NPUs "
                f"after {timeout_seconds:.1f}s; occupied={occupied}"
            )
        if occupied:
            idle_since = None
            print(f"[pypto-profile] waiting for empty physical NPUs: {occupied}", flush=True)
        else:
            if idle_since is None:
                idle_since = now
            idle_for = now - idle_since
            if idle_for >= stability_seconds:
                return {
                    "status": "empty",
                    "physical_devices": devices,
                    "required_stability_seconds": stability_seconds,
                    "checks": checks,
                    "started_at": started.isoformat(),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            print(
                f"[pypto-profile] physical NPUs {devices} empty for {idle_for:.1f}s; "
                f"requiring {stability_seconds:.1f}s",
                flush=True,
            )
        time.sleep(1.0)


def _record_pid_sample(
    *,
    device: int,
    pids: list[int],
    observed_pids: set[int],
    previous_nonempty_pids: tuple[int, ...] | None,
    timestamp: str,
) -> tuple[dict[str, object], dict[str, object] | None, tuple[int, ...] | None]:
    current = tuple(sorted(pids))
    observed_pids.update(current)
    sample = {
        "timestamp": timestamp,
        "device": device,
        "pids": list(current),
    }
    transition = None
    if current and previous_nonempty_pids is not None and current != previous_nonempty_pids:
        transition = {
            "timestamp": timestamp,
            "device": device,
            "previous_pids": list(previous_nonempty_pids),
            "current_pids": list(current),
        }
    return sample, transition, current or previous_nonempty_pids


def main() -> int:
    args, command = parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.allow_existing:
        print(f"error: refusing non-empty output directory: {output}")
        return 2
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    try:
        _validate_ptoas_root(environment)
    except RuntimeError as error:
        print(f"error: {error}")
        return 2
    started = datetime.now(timezone.utc)
    try:
        device_preflight = _wait_for_empty_devices(
            args.physical_devices,
            args.empty_preflight_seconds,
            args.empty_preflight_timeout,
        )
    except (OSError, RuntimeError) as error:
        print(f"error: physical NPU preflight failed: {error}")
        return 2
    observed_pids_by_device: dict[int, set[int]] = {
        device: set() for device in args.physical_devices
    }
    peak_processes_by_device: dict[int, int] = {
        device: 0 for device in args.physical_devices
    }
    environment_samples: list[dict[str, object]] = []
    pid_samples: list[dict[str, object]] = []
    pid_transitions: list[dict[str, object]] = []
    previous_nonempty_pids_by_device: dict[int, tuple[int, ...] | None] = {
        device: None for device in args.physical_devices
    }
    monitor_errors: list[str] = []
    contaminated = False
    with tempfile.TemporaryDirectory(prefix="pypto-profile-bootstrap-") as temporary:
        bootstrap = Path(temporary)
        (bootstrap / "sitecustomize.py").write_text(
            "import importlib.util\n"
            f"_spec = importlib.util.spec_from_file_location('pypto_profile_hook', {str(HOOK)!r})\n"
            "_module = importlib.util.module_from_spec(_spec)\n"
            "_spec.loader.exec_module(_module)\n"
            "_module.install()\n",
            encoding="ascii",
        )
        env = os.environ.copy()
        env["PYPTO_PROFILE_ARTIFACT_ROOT"] = str(output)
        env["PYPTO_PROFILE_SWIMLANE_LEVEL"] = str(args.level)
        env["PYPTO_PROFILE_PROGRAMS"] = ",".join(args.program)
        env["PYPTO_PROFILE_CAPTURE_DISPATCHES"] = json.dumps(dict(args.capture_dispatch), sort_keys=True)
        env["PYPTO_PROFILE_BYPASS_PROGRAMS"] = ",".join(args.bypass_program)
        # Large outlined graphs can exceed the normal 45 s watchdog during
        # dep-gen. Preserve explicit operator choices, but make profiling usable.
        env.setdefault("SIMPLER_OP_EXECUTE_TIMEOUT_US", "300000000")
        env.setdefault("SIMPLER_STREAM_SYNC_TIMEOUT_MS", "310000")
        previous = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(bootstrap) if not previous else f"{bootstrap}{os.pathsep}{previous}"
        process = subprocess.Popen(command, env=env)
        while True:
            for device in args.physical_devices:
                try:
                    environment_samples.append(_npu_environment_sample(device))
                    pids = _npu_processes(device)
                    timestamp = datetime.now(timezone.utc).isoformat()
                    pid_sample, pid_transition, previous_nonempty = _record_pid_sample(
                        device=device,
                        pids=pids,
                        observed_pids=observed_pids_by_device[device],
                        previous_nonempty_pids=previous_nonempty_pids_by_device[device],
                        timestamp=timestamp,
                    )
                    pid_samples.append(pid_sample)
                    if pid_transition is not None:
                        pid_transitions.append(pid_transition)
                    previous_nonempty_pids_by_device[device] = previous_nonempty
                    peak_processes_by_device[device] = max(
                        peak_processes_by_device[device], len(pids)
                    )
                    if len(pids) > 1:
                        contaminated = True
                except (OSError, RuntimeError) as error:
                    monitor_errors.append(f"NPU {device}: {error}")
            returncode = process.poll()
            if returncode is not None:
                break
            time.sleep(1.0)

    child_returncode = returncode
    lease_changed = any(
        len(pids) != 1 for pids in observed_pids_by_device.values()
    ) if args.physical_devices else False
    contaminated = contaminated or lease_changed
    topology_audit: dict[str, object] | None = None
    if child_returncode == 0:
        try:
            topology_audit = _topology_audit(output, args.topology_contract)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            topology_audit = {
                "schema_version": 1,
                "supported": False,
                "reason": f"{type(error).__name__}: {error}",
            }
        (output / "topology_audit.json").write_text(
            json.dumps(topology_audit, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if not topology_audit.get("supported"):
            returncode = 4
    if contaminated or monitor_errors:
        returncode = returncode if returncode else 3

    run_record = {
        "schema_version": 1,
        "collector": "pypto-serving-native-dfx",
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "returncode": returncode,
        "child_returncode": child_returncode,
        "cwd": str(Path.cwd()),
        "command": command,
        "host": platform.node(),
        "selected_programs": sorted(args.program),
        "capture_dispatches": dict(args.capture_dispatch),
        "bypassed_programs": sorted(args.bypass_program),
        "swimlane_level": args.level,
        "topology_contract": (
            str(args.topology_contract.resolve()) if args.topology_contract is not None else None
        ),
        "topology_audit": topology_audit,
        "timeouts": {
            "SIMPLER_OP_EXECUTE_TIMEOUT_US": env["SIMPLER_OP_EXECUTE_TIMEOUT_US"],
            "SIMPLER_STREAM_SYNC_TIMEOUT_MS": env["SIMPLER_STREAM_SYNC_TIMEOUT_MS"],
        },
        "npu_monitor": {
            "device": args.npu_device,
            "physical_devices": args.physical_devices,
            "device_preflight": device_preflight,
            "observed_pids": sorted(
                {pid for pids in observed_pids_by_device.values() for pid in pids}
            ),
            "observed_pids_by_device": {
                str(device): sorted(pids)
                for device, pids in observed_pids_by_device.items()
            },
            "peak_processes_by_device": {
                str(device): count
                for device, count in peak_processes_by_device.items()
            },
            "lease_changed": lease_changed,
            "pid_samples": pid_samples,
            "pid_transitions": pid_transitions,
            "contaminated": contaminated,
            "errors": monitor_errors,
        },
        "npu_environment": {
            "samples": environment_samples,
            "summary": _environment_summary(environment_samples),
            "summary_by_device": {
                str(device): _environment_summary(
                    [sample for sample in environment_samples if sample.get("device") == device]
                )
                for device in args.physical_devices
            },
            "measurement_tail": _environment_summary(environment_samples[-10:]),
        },
    }
    (output / "collection_run.json").write_text(
        json.dumps(run_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
