#!/usr/bin/env python3
"""Run a Python command with isolated PyPTO timewarp simulation enabled."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HOOK = Path(__file__).with_name("install_timewarp_hook.py").resolve()
NATIVE_LAUNCHER = Path(__file__).resolve().parents[2] / "pypto-emulate" / "scripts" / "run_sleep_a2a3_impl.py"
TIMEKEEPER = Path(__file__).with_name("timekeeper.py").resolve()


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--memory-profile", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--memory-audit", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--runtime-lib-dir", type=Path)
    parser.add_argument("--simpler-log-level", choices=("debug", "info", "timing", "warn", "error", "null"))
    parser.add_argument("--sim-aicpu-threads", type=int, default=0)
    parser.add_argument(
        "--expected-completed-steps",
        type=int,
        help="required exact measured step-delivery count for causal virtual-time acceptance",
    )
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--no-strict", action="store_true")
    parser.add_argument(
        "--allow-deadline-overrun",
        action="store_true",
        help="diagnostic-only; acceptance rejects host control-plane wall-time overruns",
    )
    parser.add_argument("--allow-non-strict-memory-profile", action="store_true")
    parser.add_argument(
        "--python",
        type=Path,
        default=Path("/data/disk1/liangkaiyi/pypto-serving/.venv-ci-7302/bin/python"),
        help="runtime Python used by the child serving command",
    )
    parser.add_argument(
        "--ptoas-root",
        type=Path,
        default=Path("/data/disk1/liangkaiyi/pypto-serving/.venv"),
    )
    parser.add_argument(
        "--pypto-lib",
        type=Path,
        default=Path("/data/disk1/liangkaiyi/pypto-serving/.pypto-lib-ci"),
    )
    parser.add_argument(
        "--pypto-cache-dir",
        type=Path,
        default=Path("/data/disk1/liangkaiyi/pypto-serving/artifacts/pypto_cache_ci_7302"),
    )
    parser.add_argument(
        "--pypto-serving",
        type=Path,
        default=Path("/data/disk1/liangkaiyi/pypto-serving"),
    )
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    if args.sim_aicpu_threads not in (0, *range(2, 17)):
        parser.error("--sim-aicpu-threads must be 0 or in [2, 16]")
    if args.sim_aicpu_threads > 4 and args.runtime_lib_dir is None:
        parser.error("--sim-aicpu-threads above 4 requires --runtime-lib-dir")
    if args.expected_completed_steps is not None and args.expected_completed_steps <= 0:
        parser.error("--expected-completed-steps must be positive")
    return args, command


def _wait_for_server(path: Path, process: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"timekeeper exited during startup with {process.returncode}")
        if path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(0.2)
                    client.connect(str(path))
                return
            except OSError:
                pass
        time.sleep(0.02)
    raise TimeoutError(f"timekeeper socket did not become ready: {path}")


def _load_client(socket_path: Path, timeout_s: float):
    spec = importlib.util.spec_from_file_location("pypto_timewarp_launcher_clock", TIMEKEEPER)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load timekeeper client")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TimewarpClient(str(socket_path), timeout_s)


def _load_native_launcher():
    spec = importlib.util.spec_from_file_location("pypto_timewarp_native_launcher", NATIVE_LAUNCHER)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load a2a3 sleep launcher implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cached_virtual_memory_interposer(native_launcher, cache_root: Path) -> Path:
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        raise RuntimeError("C++ compiler is required for native virtual memory")
    version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True, timeout=30
    ).stdout
    source = Path(native_launcher.VMEM_SOURCE).resolve(strict=True)
    digest = hashlib.sha256()
    digest.update(b"pypto-vmem-interposer-v1\0")
    digest.update(source.read_bytes())
    digest.update(str(Path(compiler).resolve()).encode("utf-8"))
    digest.update(version.encode("utf-8"))
    digest.update(b"-std=c++17\0-O2\0-fPIC\0-shared\0-ldl\0-pthread")
    directory = cache_root.resolve() / "interposers"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"libpypto_sleep_virtual_memory-{digest.hexdigest()}.so"
    lock_path = output.with_suffix(output.suffix + ".lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not output.is_file():
            temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
            try:
                native_launcher._build_virtual_memory_interposer(temporary)
                if not temporary.is_file() or temporary.stat().st_size == 0:
                    raise RuntimeError("virtual-memory interposer build produced no output")
                os.replace(temporary, output)
            finally:
                temporary.unlink(missing_ok=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return output


def _validate_output(path: Path | None, label: str) -> Path | None:
    if path is None:
        return None
    resolved = path.resolve()
    if resolved.exists():
        raise ValueError(f"refusing existing {label}: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _resolve_runtime_lib_dir(path: Path | None) -> Path | None:
    if path is None:
        return None
    resolved = path.resolve()
    relative = Path("a2a3/onboard/tensormap_and_ringbuffer/libhost_runtime.so")
    for candidate in (resolved, resolved / "lib"):
        if (candidate / relative).is_file():
            return candidate
    raise ValueError(
        "custom simulator runtime must contain "
        f"{relative} directly or under lib/: {resolved}"
    )


def _publish_measurement_control(socket_path: Path) -> Path | None:
    raw = os.environ.get("PYPTO_STANDALONE_TIMEWARP_CONTROL", "").strip()
    if not raw:
        return None
    path = Path(raw).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "socket_path": str(socket_path),
                "launcher_pid": os.getpid(),
                "published_monotonic_ns": time.monotonic_ns(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    temporary.replace(path)
    return path


def _previous_sitecustomize_bootstrap(pythonpath: str) -> str:
    for entry in pythonpath.split(os.pathsep):
        if not entry:
            continue
        upstream = (Path(entry) / "sitecustomize.py").resolve()
        if upstream.is_file():
            return (
                "import importlib.util as _previous_importlib_util\n"
                f"_previous_spec = _previous_importlib_util.spec_from_file_location('pypto_previous_sitecustomize', {str(upstream)!r})\n"
                "_previous_module = _previous_importlib_util.module_from_spec(_previous_spec)\n"
                "_previous_spec.loader.exec_module(_previous_module)\n"
            )
    return ""


def main() -> int:
    args, command = parse_args()
    plan = args.plan.resolve()
    if not plan.is_file():
        print(f"error: plan does not exist: {plan}", file=sys.stderr)
        return 2
    try:
        plan_data = json.loads(plan.read_text(encoding="utf-8"))
        if plan_data.get("execution_mode") != "timewarp" or plan_data.get("backend") != "a2a3":
            raise ValueError("plan is not an a2a3 timewarp plan")
        strategy = str(
            plan_data.get("timewarp", {}).get(
                "execution_strategy", "diagnostic_zero_duration_analytical_graph"
            )
        )
        native_kernel_delay = strategy == "native_control_flow_causal_kernel_delay"
        causal_virtual_time = strategy in {
            "native_control_flow_causal_virtual_time",
            "native_control_flow_tp_task_causal_replay",
        }
        if strategy not in {
            "native_control_flow_causal_virtual_time",
            "native_control_flow_causal_kernel_delay",
            "native_control_flow_tp_task_causal_replay",
            "diagnostic_zero_duration_analytical_graph",
        }:
            raise ValueError(f"unsupported timewarp execution strategy: {strategy}")
        if strategy == "native_control_flow_causal_virtual_time" and not plan_data.get(
            "timewarp", {}
        ).get(
            "acceptance_eligible", False
        ):
            raise ValueError("causal virtual-time plan is not acceptance eligible")
        if causal_virtual_time and args.expected_completed_steps is None:
            raise ValueError(
                "causal virtual-time acceptance requires --expected-completed-steps"
            )
        memory_profile = args.memory_profile.resolve() if args.memory_profile else None
        if memory_profile is not None and not memory_profile.is_file():
            raise ValueError(f"memory profile does not exist: {memory_profile}")
        if args.allow_non_strict_memory_profile:
            raise ValueError("a2a3 timewarp requires a strict memory profile")
        runtime_lib_dir = _resolve_runtime_lib_dir(args.runtime_lib_dir)
        for path, label in (
            (args.python, "python"),
            (args.ptoas_root, "PTOAS_ROOT"),
            (args.pypto_lib, "pypto-lib"),
            (args.pypto_cache_dir, "pypto-cache-dir"),
            (args.pypto_serving, "pypto-serving"),
        ):
            if not path.exists():
                raise ValueError(f"{label} does not exist: {path}")
        telemetry = _validate_output(args.telemetry, "telemetry file")
        memory_audit = _validate_output(args.memory_audit, "memory audit file")
        trace = _validate_output(args.trace, "trace file")
        snapshot = _validate_output(args.snapshot, "snapshot file")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    native_launcher = _load_native_launcher()
    try:
        device_preflight = native_launcher._empty_device_preflight(command)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="pypto-timewarp-") as temporary:
        root = Path(temporary)
        socket_path = root / "timekeeper.sock"
        clock_path = root / "timekeeper.clock"
        bootstrap = root / "bootstrap"
        bootstrap.mkdir()
        control_path = root / "virtual-memory-control.bin"
        interposer_path = _cached_virtual_memory_interposer(
            native_launcher, args.pypto_cache_dir.parent
        )
        control_path.write_bytes(native_launcher._initial_control_record())
        audit_path = telemetry if telemetry is not None else root / "sleep-audit.jsonl"
        causal_result_path = (
            audit_path.parent / "causal-runtime-results.jsonl"
            if causal_virtual_time
            else None
        )
        if causal_result_path is not None and causal_result_path.exists():
            print(
                f"error: causal runtime result file already exists: {causal_result_path}",
                file=sys.stderr,
            )
            return 2
        memory_audit_path = (
            memory_audit if memory_audit is not None else root / "memory-audit.jsonl"
        )
        previous_pythonpath = os.environ.get("PYTHONPATH", "")
        previous_bootstrap = _previous_sitecustomize_bootstrap(previous_pythonpath)
        (bootstrap / "sitecustomize.py").write_text(
            previous_bootstrap
            + "import importlib.util\n"
            f"_spec = importlib.util.spec_from_file_location('pypto_timewarp_hook', {str(HOOK)!r})\n"
            "_module = importlib.util.module_from_spec(_spec)\n"
            "_spec.loader.exec_module(_module)\n"
            "_module.install()\n",
            encoding="ascii",
        )
        server_command = [
            sys.executable,
            str(TIMEKEEPER),
            "--socket",
            str(socket_path),
            "--clock",
            str(clock_path),
        ]
        if trace is not None:
            server_command.extend(("--trace", str(trace)))
        server = subprocess.Popen(
            server_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        returncode = 2
        try:
            _wait_for_server(socket_path, server, min(args.timeout_s, 10.0))
            _publish_measurement_control(socket_path)
            env = os.environ.copy()
            env.update(
                {
                    "PYPTO_TIMEWARP_PLAN": str(plan),
                    "PYPTO_TIMEWARP_SOCKET": str(socket_path),
                    "PYPTO_TIMEWARP_CLOCK": str(clock_path),
                    "PYPTO_TIMEWARP_TIMEOUT_S": str(args.timeout_s),
                    "PYPTO_TIMEWARP_STRICT": "0" if args.no_strict else "1",
                    "PTOAS_ROOT": str(args.ptoas_root),
                    "PYPTO_LIB_ROOT": str(args.pypto_lib),
                    "PYPTO_CACHE_DIR": str(args.pypto_cache_dir),
                    "PYPTO_TIMEWARP_AICPU_THREADS": str(args.sim_aicpu_threads),
                    "PYPTO_SLEEP_AUDIT": str(audit_path),
                    "PYPTO_SLEEP_MEMORY_AUDIT": str(memory_audit_path),
                    "PYPTO_SLEEP_VMEM_CONTROL": str(control_path),
                    "PYPTO_SLEEP_ZERO_DURATION": "0" if native_kernel_delay else "1",
                }
            )
            previous_preload = env.get("LD_PRELOAD", "").strip()
            env["LD_PRELOAD"] = (
                str(interposer_path)
                if not previous_preload
                else f"{interposer_path} {previous_preload}"
            )
            if causal_result_path is not None:
                env["PYPTO_CAUSAL_TIMEWARP_RESULTS"] = str(causal_result_path)
            if memory_profile is not None:
                env["PYPTO_TIMEWARP_MEMORY_PROFILE"] = str(memory_profile)
            if device_preflight is not None:
                env["PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT"] = json.dumps(
                    device_preflight, sort_keys=True, separators=(",", ":")
                )
            if args.allow_non_strict_memory_profile:
                env["PYPTO_TIMEWARP_MEMORY_ALLOW_NON_STRICT"] = "1"
            if telemetry is not None:
                env["PYPTO_TIMEWARP_TELEMETRY"] = str(telemetry)
            if runtime_lib_dir is not None:
                env["PYPTO_TIMEWARP_RUNTIME_LIB_DIR"] = str(runtime_lib_dir)
            if args.simpler_log_level is not None:
                env["PYPTO_TIMEWARP_SIMPLER_LOG_LEVEL"] = args.simpler_log_level.upper()
            previous_pythonpath = env.get("PYTHONPATH", "")
            fixed_pythonpath = os.pathsep.join(
                [str(bootstrap), str(args.pypto_serving), str(args.pypto_lib)]
            )
            identity_pythonpath = os.pathsep.join(
                [str(args.pypto_serving), str(args.pypto_lib)]
                + ([previous_pythonpath] if previous_pythonpath else [])
            )
            env["PYPTO_CACHE_IDENTITY_PYTHONPATH"] = identity_pythonpath
            env["PYTHONPATH"] = (
                fixed_pythonpath
                if not previous_pythonpath
                else f"{fixed_pythonpath}{os.pathsep}{previous_pythonpath}"
            )
            returncode = native_launcher._run_command(command, env).returncode
            if returncode == 0:
                try:
                    memory_data = json.loads(memory_profile.read_text(encoding="utf-8"))
                    native_launcher._validate_audit(
                        audit_path,
                        plan_data,
                        expected_zero_duration=not native_kernel_delay,
                    )
                    native_launcher._validate_memory_audit(
                        memory_audit_path,
                        native_launcher._memory_expectations(memory_data),
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"error: a2a3 sleep replacement audit failed: {error}", file=sys.stderr)
                    returncode = 4
            state = _load_client(socket_path, args.timeout_s).snapshot()
            if device_preflight is not None:
                state["device_preflight"] = device_preflight
            if memory_audit is not None:
                state["memory_audit"] = str(memory_audit)
            if snapshot is not None:
                snapshot.write_text(
                    json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
            if returncode == 0 and (
                state.get("pending_steps") or int(state.get("output_pending", 0)) != 0
            ):
                raise RuntimeError(
                    "timewarp ended with unresolved steps or observer outputs: "
                    f"steps={sorted(state.get('pending_steps', {}))}, "
                    f"output_pending={state.get('output_pending')}"
                )
            if (
                returncode == 0
                and not native_kernel_delay
                and int(state.get("deadline_overrun_count", 0)) > 0
                and not args.allow_deadline_overrun
            ):
                raise RuntimeError(
                    "timewarp host control plane exceeded modeled deadlines: "
                    f"count={state['deadline_overrun_count']}, "
                    f"total_ns={state['deadline_overrun_total_ns']}, "
                    f"max_ns={state['deadline_overrun_max_ns']}"
                )
            if returncode == 0 and causal_virtual_time:
                missing_progress = {
                    name: int(state.get(name, 0))
                    for name in ("graph_events", "completed_steps", "jumps", "jumped_ns")
                    if int(state.get(name, 0)) <= 0
                }
                if missing_progress:
                    raise RuntimeError(
                        "causal virtual-time run made no modeled clock progress: "
                        f"{missing_progress}"
                    )
                completed_steps = int(state.get("completed_steps", 0))
                if completed_steps != args.expected_completed_steps:
                    raise RuntimeError(
                        "causal virtual-time run delivered an unexpected step count: "
                        f"expected={args.expected_completed_steps}, actual={completed_steps}"
                    )
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            returncode = 3
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)

    if telemetry is not None and returncode == 0:
        try:
            records = [json.loads(line) for line in telemetry.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError) as error:
            print(f"error: invalid timewarp telemetry: {error}", file=sys.stderr)
            return 4
        if not records:
            print("error: no timewarp stub executed", file=sys.stderr)
            return 4
        unmodeled = [record for record in records if record.get("event") == "unmodeled_stub_execution"]
        if unmodeled:
            print(f"error: unmodeled stubs executed: {unmodeled}", file=sys.stderr)
            return 5
        print(
            f"[pypto-timewarp] strategy={strategy} executed {len(records)} unique modeled stubs",
            file=sys.stderr,
        )
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
