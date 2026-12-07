#!/usr/bin/env python3
"""Launch a standalone HTTP service, run deterministic requests, and stop it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _request(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 10.0) -> Any:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise urllib.error.HTTPError(
            error.url, error.code, f"{error.reason}: {body}", error.headers, None
        ) from error


def _wait_ready(base_url: str, process: subprocess.Popen[Any], timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"standalone server exited during startup: {process.returncode}")
        try:
            health = _request(f"{base_url}/health", timeout=2.0)
            if health.get("status") == "ready":
                return health
        except (OSError, ValueError, urllib.error.URLError) as error:
            last_error = error
        time.sleep(0.25)
    raise TimeoutError(f"standalone server did not become ready: {last_error!r}")


def _timewarp_measurement_command(
    command: str, control_path: Path | None = None
) -> bool:
    socket_path = os.environ.get("PYPTO_TIMEWARP_SOCKET")
    if not socket_path and control_path is not None and control_path.is_file():
        control = json.loads(control_path.read_text(encoding="utf-8"))
        if control.get("schema_version") != 1:
            raise RuntimeError("invalid timewarp measurement control schema")
        socket_path = str(control.get("socket_path", ""))
    if not socket_path:
        return False
    request = json.dumps({"command": command}).encode("ascii") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(30.0)
        client.connect(socket_path)
        client.sendall(request)
        response = json.loads(client.makefile("rb").readline())
    if not response.get("ok"):
        raise RuntimeError(
            str(response.get("error", f"timewarp {command} failed"))
        )
    return True


def _begin_measurement_if_timewarp(control_path: Path | None = None) -> bool:
    return _timewarp_measurement_command("begin_measurement", control_path)


def _end_measurement_if_timewarp(control_path: Path | None = None) -> bool:
    return _timewarp_measurement_command("end_measurement", control_path)


def _npu_processes(device: int) -> list[int]:
    result = subprocess.run(
        ["npu-smi", "info", "-t", "proc-mem", "-i", str(device)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"npu-smi failed for device {device}")
    return sorted(
        {
            int(raw_pid)
            for raw_pid in re.findall(
                r"Process id:(\d+)\s+Process name:.*?Process memory\(MB\):\d+",
                result.stdout,
            )
        }
    )


def _wait_for_empty_devices(
    devices: list[int], stability_seconds: float, timeout_seconds: float = 0.0
) -> dict[str, Any] | None:
    if not devices or stability_seconds <= 0:
        return None
    started = datetime.now(timezone.utc)
    wait_started = time.monotonic() if timeout_seconds > 0 else None
    idle_since: float | None = None
    checks = 0
    while True:
        occupied = {
            device: pids
            for device in devices
            if (pids := _npu_processes(device))
        }
        checks += 1
        now = time.monotonic()
        if wait_started is not None and now - wait_started >= timeout_seconds:
            raise RuntimeError(
                "timed out waiting for stable empty physical NPUs "
                f"{devices} after {timeout_seconds:.1f}s; occupied={occupied}"
            )
        if occupied:
            idle_since = None
            print(f"[standalone-workload] waiting for empty physical NPUs: {occupied}", flush=True)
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
                f"[standalone-workload] physical NPUs {devices} empty for {idle_for:.1f}s; "
                f"requiring {stability_seconds:.1f}s",
                flush=True,
            )
        time.sleep(1.0)


class _DeviceLeaseMonitor:
    def __init__(self, devices: list[int], interval: float) -> None:
        self.devices = devices
        self.interval = interval
        self.observed = {device: set() for device in devices}
        self.peak = {device: 0 for device in devices}
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pypto-device-lease", daemon=True)
        self._started = False

    def _run(self) -> None:
        while not self._stop.is_set():
            for device in self.devices:
                try:
                    pids = _npu_processes(device)
                    self.observed[device].update(pids)
                    self.peak[device] = max(self.peak[device], len(pids))
                except (OSError, RuntimeError) as error:
                    self.errors.append(f"NPU {device}: {error}")
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self.devices:
            self._thread.start()
            self._started = True

    def stop(self) -> dict[str, Any]:
        if self.devices and self._started:
            self._stop.set()
            self._thread.join(timeout=max(30.0, self.interval * 2))
            if self._thread.is_alive():
                self.errors.append("device lease monitor did not stop")
        lease_changed = any(len(pids) != 1 for pids in self.observed.values()) if self.devices else False
        contaminated = lease_changed or any(count > 1 for count in self.peak.values()) or bool(self.errors)
        return {
            "physical_devices": self.devices,
            "observed_pids_by_device": {
                str(device): sorted(pids) for device, pids in self.observed.items()
            },
            "peak_processes_by_device": {
                str(device): count for device, count in self.peak.items()
            },
            "lease_changed": lease_changed,
            "contaminated": contaminated,
            "errors": self.errors,
        }


def _load_request_file(path: Path) -> list[dict[str, Any]]:
    text = path.resolve().read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(document, dict):
        if document.get("schema_version") != 1 or not isinstance(document.get("requests"), list):
            raise ValueError(f"request file object must use schema_version 1 and contain requests: {path}")
        document = document["requests"]
    if not isinstance(document, list) or not document:
        raise ValueError(f"request file must contain a non-empty JSON array or JSONL: {path}")
    if not all(isinstance(value, dict) for value in document):
        raise ValueError(f"every request file entry must be a JSON object: {path}")
    return document


def _load_payloads(inline: list[str], files: list[Path], label: str) -> list[dict[str, Any]]:
    payloads = [json.loads(value) for value in inline]
    for path in files:
        payloads.extend(_load_request_file(path))
    if not all(isinstance(value, dict) for value in payloads):
        raise ValueError(f"every {label} request must be a JSON object")
    return payloads


def _load_offsets_file(path: Path, expected: int, label: str) -> list[float]:
    document = json.loads(path.resolve().read_text(encoding="utf-8"))
    if not isinstance(document, list) or len(document) != expected:
        raise ValueError(f"{label} offsets must be a JSON list with {expected} entries")
    offsets: list[float] = []
    for value in document:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{label} offsets must be non-negative numbers")
        offsets.append(float(value))
    if offsets != sorted(offsets):
        raise ValueError(f"{label} offsets must be sorted")
    return offsets


def _load_workload_contract(
    path: Path,
    request_files: list[Path],
    warmup_request_files: list[Path],
    has_inline_requests: bool,
) -> dict[str, Any]:
    contract_path = path.resolve()
    document = json.loads(contract_path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1 or document.get("kind") != "pypto_workload_contract":
        raise ValueError("--workload-contract must be a schema-v1 pypto_workload_contract")
    contract_sha = document.get("workload_contract_sha256")
    manifest_sha = document.get("manifest_sha256")
    if not isinstance(contract_sha, str) or not isinstance(manifest_sha, str):
        raise ValueError("workload contract has no canonical identity")
    if has_inline_requests:
        raise ValueError("contract-bound workloads require materialized request files, not inline requests")
    for request_path in [*warmup_request_files, *request_files]:
        request_document = json.loads(request_path.resolve().read_text(encoding="utf-8"))
        if not isinstance(request_document, dict):
            raise ValueError(f"contract-bound request file must be a schema object: {request_path}")
        if request_document.get("workload_contract_sha256") != contract_sha:
            raise ValueError(f"request file contract identity mismatch: {request_path}")
        if request_document.get("manifest_sha256") != manifest_sha:
            raise ValueError(f"request file manifest identity mismatch: {request_path}")
    return {
        "path": str(contract_path),
        "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "workload_contract_sha256": contract_sha,
        "manifest_sha256": manifest_sha,
    }


def _validate_exact_completion(payload: dict[str, Any], response: dict[str, Any]) -> None:
    expected_output = payload.get("max_tokens")
    if type(expected_output) is not int or expected_output < 1:
        raise RuntimeError("exact completion validation requires a positive integer max_tokens")
    usage = response.get("usage")
    choices = response.get("choices")
    if not isinstance(usage, dict) or not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError("completion response is missing exact usage or choice evidence")
    if usage.get("completion_tokens") != expected_output:
        raise RuntimeError(
            f"completion token mismatch: expected {expected_output}, got {usage.get('completion_tokens')!r}"
        )
    prompt = payload.get("prompt")
    if isinstance(prompt, list) and usage.get("prompt_tokens") != len(prompt):
        raise RuntimeError(
            f"prompt token mismatch: expected {len(prompt)}, got {usage.get('prompt_tokens')!r}"
        )
    if choices[0].get("finish_reason") != "length":
        raise RuntimeError(
            f"exact completion requires finish_reason='length', got {choices[0].get('finish_reason')!r}"
        )


def _peak_overlap(records: list[dict[str, Any]]) -> int:
    events = [
        event
        for record in records
        for event in (
            (int(record["request_started_ns"]), 1),
            (int(record["request_ended_ns"]), -1),
        )
    ]
    active = peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta
        peak = max(peak, active)
    return peak


def _run_payloads(
    base_url: str,
    payloads: list[dict[str, Any]],
    timeout: float,
    concurrency: int,
    phase: str,
    require_exact_completion: bool,
    arrival_offsets_ms: list[float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not payloads:
        return [], {"requested_concurrency": concurrency, "peak_http_overlap": 0, "waves": 0}
    phase_started_ns = time.monotonic_ns()
    records: list[dict[str, Any]] = []

    def execute(
        index: int,
        wave_index: int | None,
        payload: dict[str, Any],
        barrier: threading.Barrier | None,
        scheduled_offset_ms: float | None = None,
        admission: threading.Semaphore | None = None,
    ) -> dict[str, Any]:
        if barrier is not None:
            barrier.wait(timeout=30.0)
        scheduled_arrival_ns = None
        admitted_ns = None
        if scheduled_offset_ms is not None:
            scheduled_arrival_ns = phase_started_ns + int(scheduled_offset_ms * 1e6)
            delay_ns = scheduled_arrival_ns - time.monotonic_ns()
            if delay_ns > 0:
                time.sleep(delay_ns / 1e9)
            arrived_ns = time.monotonic_ns()
            if admission is None:
                raise AssertionError("scheduled request has no admission semaphore")
            admission.acquire()
            admitted_ns = time.monotonic_ns()
        else:
            arrived_ns = time.monotonic_ns()
        request_started_ns = time.monotonic_ns()
        try:
            response = _request(
                f"{base_url}/v1/completions",
                method="POST",
                payload=payload,
                timeout=timeout,
            )
        finally:
            if admission is not None:
                admission.release()
        request_ended_ns = time.monotonic_ns()
        if not isinstance(response, dict):
            raise RuntimeError(f"{phase} request {index} returned a non-object response")
        if require_exact_completion:
            _validate_exact_completion(payload, response)
        return {
            "index": index,
            "wave": wave_index,
            "request": payload,
            "response": response,
            "request_started_ns": request_started_ns,
            "request_ended_ns": request_ended_ns,
            "start_offset_ms": (request_started_ns - phase_started_ns) / 1e6,
            "wall_duration_ms": (request_ended_ns - request_started_ns) / 1e6,
            **(
                {}
                if scheduled_offset_ms is None
                else {
                    "scheduled_offset_ms": scheduled_offset_ms,
                    "scheduled_arrival_ns": scheduled_arrival_ns,
                    "client_queue_ms": (admitted_ns - arrived_ns) / 1e6,
                }
            ),
        }

    def collect_results(futures: list[Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        errors: list[BaseException] = []
        for future in futures:
            try:
                results.append(future.result())
            except BaseException as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            details = "; ".join(f"{type(error).__name__}: {error}" for error in errors)
            raise RuntimeError(f"{phase} requests failed ({len(errors)}): {details}")
        return results

    wave_count = 0
    if arrival_offsets_ms is not None:
        if len(arrival_offsets_ms) != len(payloads):
            raise ValueError("arrival offsets must match payload count")
        admission = threading.Semaphore(concurrency)
        with ThreadPoolExecutor(
            max_workers=len(payloads), thread_name_prefix=f"pypto-{phase}-scheduled"
        ) as pool:
            futures = [
                pool.submit(
                    execute,
                    index,
                    None,
                    payload,
                    None,
                    arrival_offsets_ms[index - 1],
                    admission,
                )
                for index, payload in enumerate(payloads, start=1)
            ]
            records.extend(collect_results(futures))
    else:
        with ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix=f"pypto-{phase}"
        ) as pool:
            for wave_start in range(0, len(payloads), concurrency):
                wave_count += 1
                wave = payloads[wave_start : wave_start + concurrency]
                barrier = threading.Barrier(len(wave))
                futures = [
                    pool.submit(execute, wave_start + offset + 1, wave_count, payload, barrier)
                    for offset, payload in enumerate(wave)
                ]
                records.extend(collect_results(futures))
    records.sort(key=lambda record: int(record["index"]))
    peak = _peak_overlap(records)
    if concurrency > 1 and peak < 2:
        raise RuntimeError(f"{phase} concurrency requested {concurrency}, but no HTTP requests overlapped")
    return records, {
        "requested_concurrency": concurrency,
        "peak_http_overlap": peak,
        "waves": wave_count if arrival_offsets_ms is None else None,
        "arrival_mode": "waves" if arrival_offsets_ms is None else "scheduled_offsets",
        "phase_wall_ms": (time.monotonic_ns() - phase_started_ns) / 1e6,
    }


def _admission_validation_error(
    args: argparse.Namespace,
    warmup_requests: list[dict[str, Any]],
    requests: list[dict[str, Any]],
) -> str | None:
    if not args.admission_target:
        return None
    if args.admission_target > args.request_concurrency:
        return "--admission-target cannot exceed --request-concurrency"
    if args.admission_target > len(requests):
        return "--admission-target cannot exceed measured request count"
    if args.admission_repeat:
        if args.request_concurrency != args.admission_target:
            return "repeat admission requires measured concurrency to equal the target"
        if len(requests) % args.admission_target:
            return "repeat admission requires complete measured waves"
    if warmup_requests:
        if not args.admission_repeat:
            return "admission warmup requires --admission-repeat"
        if args.warmup_concurrency != args.admission_target:
            return "admission warmup concurrency must equal the target"
        if len(warmup_requests) % args.admission_target:
            return "admission warmup requires complete waves"
    return None


def _hook_bootstrap_source(
    hook_specs: list[tuple[str, Path]], previous_pythonpath: str
) -> str:
    source = ["import importlib.util"]
    for entry in previous_pythonpath.split(os.pathsep):
        if not entry:
            continue
        upstream = (Path(entry) / "sitecustomize.py").resolve()
        if not upstream.is_file():
            continue
        source.extend(
            (
                f"_upstream_spec = importlib.util.spec_from_file_location('pypto_upstream_sitecustomize', {str(upstream)!r})",
                "_upstream_module = importlib.util.module_from_spec(_upstream_spec)",
                "_upstream_spec.loader.exec_module(_upstream_module)",
            )
        )
        break
    for index, (name, hook) in enumerate(hook_specs):
        source.extend(
            (
                f"_spec_{index} = importlib.util.spec_from_file_location({name!r}, {str(hook)!r})",
                f"_module_{index} = importlib.util.module_from_spec(_spec_{index})",
                f"_spec_{index}.loader.exec_module(_module_{index})",
                f"_module_{index}.install()",
            )
        )
    return "\n".join(source) + "\n"


def _unexpected_output_entries(output: Path) -> list[Path]:
    preexisting = (
        sorted(
            output.iterdir(),
            key=lambda path: (path.stat().st_mtime_ns, str(path)),
        )
        if output.exists()
        else []
    )
    declared_control = os.environ.get("PYPTO_STANDALONE_TIMEWARP_CONTROL", "").strip()
    if not declared_control:
        return preexisting
    allowed_control = Path(declared_control).resolve()
    expected_control = (output / "timewarp-control.json").resolve()
    return [
        path
        for path in preexisting
        if not (
            path.resolve() == allowed_control
            and path.resolve() == expected_control
            and path.is_file()
        )
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8018")
    parser.add_argument("--startup-timeout", type=float, default=1800.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--physical-device", type=int, action="append", default=[])
    parser.add_argument("--empty-preflight-seconds", type=float, default=0.0)
    parser.add_argument(
        "--empty-preflight-timeout",
        type=float,
        default=0.0,
        help="fail closed after this many seconds waiting for stable empty devices; zero waits indefinitely",
    )
    parser.add_argument("--device-monitor-seconds", type=float, default=1.0)
    parser.add_argument(
        "--step-timing",
        type=Path,
        help="record model-adapter scheduler-step wall timing in JSONL",
    )
    parser.add_argument(
        "--step-timing-warmup-per-feature",
        type=int,
        help="override the number of initial scheduler steps excluded for each exact feature",
    )
    parser.add_argument(
        "--admission-target",
        type=int,
        default=0,
        help="profile-only: hold the first scheduler step until this many requests are staged",
    )
    parser.add_argument("--admission-timeout", type=float, default=60.0)
    parser.add_argument(
        "--admission-stabilization-seconds",
        type=float,
        default=0.0,
        help=(
            "profile-only: continue staging the same wave for this duration "
            "after reaching the admission target"
        ),
    )
    parser.add_argument(
        "--admission-repeat",
        action="store_true",
        help="profile-only: re-arm the admission gate after each completed request wave",
    )
    parser.add_argument("--warmup-request", action="append", default=[])
    parser.add_argument("--warmup-request-file", type=Path, action="append", default=[])
    parser.add_argument(
        "--warmup-offsets-ms-file",
        type=Path,
        help="sorted JSON arrival offsets for warmup requests",
    )
    parser.add_argument("--warmup-concurrency", type=int, default=1)
    parser.add_argument("--request", action="append", default=[])
    parser.add_argument("--request-file", type=Path, action="append", default=[])
    parser.add_argument(
        "--request-offsets-ms-file",
        type=Path,
        help="sorted JSON arrival offsets for measured requests",
    )
    parser.add_argument("--request-concurrency", type=int, default=1)
    parser.add_argument(
        "--workload-contract",
        type=Path,
        help="exact traffic contract binding all materialized request and offset files",
    )
    parser.add_argument(
        "--require-exact-completion",
        action="store_true",
        help="require prompt/output usage and length finish reason to match every payload",
    )
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a standalone server command is required after --")
    if not args.request and not args.request_file:
        parser.error("at least one --request or --request-file is required")
    if args.request_concurrency < 1 or args.warmup_concurrency < 1:
        parser.error("request concurrency values must be positive")
    if len(args.physical_device) != len(set(args.physical_device)) or any(
        device < 0 for device in args.physical_device
    ):
        parser.error("physical device IDs must be unique and non-negative")
    if (
        args.empty_preflight_seconds < 0
        or args.empty_preflight_timeout < 0
        or args.device_monitor_seconds <= 0
        or args.admission_stabilization_seconds < 0
    ):
        parser.error(
            "device preflight and admission stabilization values must be non-negative "
            "and monitor interval positive"
        )
    try:
        requests = _load_payloads(args.request, args.request_file, "measured")
        warmup_requests = _load_payloads(
            args.warmup_request, args.warmup_request_file, "warmup"
        )
        request_offsets_ms = (
            _load_offsets_file(args.request_offsets_ms_file, len(requests), "measured")
            if args.request_offsets_ms_file is not None
            else None
        )
        warmup_offsets_ms = (
            _load_offsets_file(
                args.warmup_offsets_ms_file, len(warmup_requests), "warmup"
            )
            if args.warmup_offsets_ms_file is not None
            else None
        )
        workload_contract = (
            _load_workload_contract(
                args.workload_contract,
                args.request_file,
                args.warmup_request_file,
                bool(args.request or args.warmup_request),
            )
            if args.workload_contract is not None
            else None
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    if args.request_concurrency > len(requests):
        parser.error("--request-concurrency cannot exceed measured request count")
    if warmup_requests and args.warmup_concurrency > len(warmup_requests):
        parser.error("--warmup-concurrency cannot exceed warmup request count")
    if args.admission_target == 1 or args.admission_target < 0:
        parser.error("--admission-target must be zero (disabled) or at least two")
    if args.admission_timeout <= 0:
        parser.error("--admission-timeout must be positive")
    if args.step_timing_warmup_per_feature is not None and args.step_timing_warmup_per_feature < 0:
        parser.error("--step-timing-warmup-per-feature must be non-negative")
    if args.admission_repeat and not args.admission_target:
        parser.error("--admission-repeat requires --admission-target")
    if (request_offsets_ms is not None or warmup_offsets_ms is not None) and workload_contract is None:
        parser.error("scheduled arrival offsets require --workload-contract")
    if args.admission_target and (
        request_offsets_ms is not None or warmup_offsets_ms is not None
    ):
        parser.error("scheduled arrival offsets cannot be combined with the admission gate")
    admission_error = _admission_validation_error(args, warmup_requests, requests)
    if admission_error is not None:
        parser.error(admission_error)

    output = args.output.resolve()
    timewarp_control_path = output / "timewarp-control.json"
    if _unexpected_output_entries(output):
        raise RuntimeError(f"refusing non-empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    device_preflight = _wait_for_empty_devices(
        args.physical_device,
        args.empty_preflight_seconds,
        args.empty_preflight_timeout,
    )
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "server.log"
    responses: list[dict[str, Any]] = []
    warmup_responses: list[dict[str, Any]] = []
    measurement_reset = False
    measurement_ended = False
    started_ns = time.monotonic_ns()
    child_env = None
    bootstrap_context = None
    hook_specs: list[tuple[str, Path]] = []
    environment_updates: dict[str, str] = {
        "PYPTO_STANDALONE_TIMEWARP_CONTROL": str(timewarp_control_path)
    }
    if args.step_timing is not None:
        step_timing = args.step_timing.resolve()
        if step_timing.exists():
            raise RuntimeError(f"refusing existing step timing output: {step_timing}")
        step_timing.parent.mkdir(parents=True, exist_ok=True)
        hook_specs.append(
            (
                "pypto_step_timing_hook",
                Path(__file__).with_name("install_step_timing_hook.py").resolve(),
            )
        )
        environment_updates["PYPTO_STEP_TIMING_PATH"] = str(step_timing)
        warmup_per_feature = (
            args.step_timing_warmup_per_feature
            if args.step_timing_warmup_per_feature is not None
            else len(warmup_requests)
        )
        environment_updates["PYPTO_STEP_TIMING_WARMUP_PER_FEATURE"] = str(
            warmup_per_feature
        )
    if args.admission_target:
        hook_specs.append(
            (
                "pypto_admission_gate_hook",
                Path(__file__).with_name("install_admission_gate_hook.py").resolve(),
            )
        )
        environment_updates["PYPTO_PROFILE_ADMISSION_TARGET"] = str(
            args.admission_target
        )
        environment_updates["PYPTO_PROFILE_ADMISSION_TIMEOUT_SECONDS"] = str(
            args.admission_timeout
        )
        environment_updates["PYPTO_PROFILE_ADMISSION_STABILIZATION_SECONDS"] = str(
            args.admission_stabilization_seconds
        )
        environment_updates["PYPTO_PROFILE_ADMISSION_REPEAT"] = (
            "1" if args.admission_repeat else "0"
        )
    if hook_specs:
        if os.environ.get("PYPTO_PROFILE_ARTIFACT_ROOT", "").strip():
            hook_specs.insert(
                0,
                (
                    "pypto_serving_profile_hook",
                    Path(__file__).with_name("install_serving_profile_hook.py").resolve(),
                ),
            )
        bootstrap_context = tempfile.TemporaryDirectory(prefix="pypto-standalone-hooks-")
        bootstrap = Path(bootstrap_context.name)
        previous_pythonpath = os.environ.get("PYTHONPATH", "")
        (bootstrap / "sitecustomize.py").write_text(
            _hook_bootstrap_source(hook_specs, previous_pythonpath), encoding="ascii"
        )
        child_env = os.environ.copy()
        child_env.update(environment_updates)
        child_env["PYTHONPATH"] = (
            str(bootstrap)
            if not previous_pythonpath
            else f"{bootstrap}{os.pathsep}{previous_pythonpath}"
        )
    elif environment_updates:
        child_env = os.environ.copy()
        child_env.update(environment_updates)
    lease_monitor = _DeviceLeaseMonitor(args.physical_device, args.device_monitor_seconds)
    lease_record: dict[str, Any] | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env,
                start_new_session=True,
            )
            try:
                health = _wait_ready(args.base_url.rstrip("/"), process, args.startup_timeout)
                lease_monitor.start()
                warmup_responses, warmup_execution = _run_payloads(
                    args.base_url.rstrip("/"),
                    warmup_requests,
                    args.request_timeout,
                    args.warmup_concurrency,
                    "warmup",
                    args.require_exact_completion,
                    warmup_offsets_ms,
                )
                if warmup_requests:
                    measurement_reset = _begin_measurement_if_timewarp(
                        timewarp_control_path
                    )
                responses, request_execution = _run_payloads(
                    args.base_url.rstrip("/"),
                    requests,
                    args.request_timeout,
                    args.request_concurrency,
                    "measure",
                    args.require_exact_completion,
                    request_offsets_ms,
                )
                if measurement_reset:
                    measurement_ended = _end_measurement_if_timewarp(
                        timewarp_control_path
                    )
                metrics = _request(f"{args.base_url.rstrip('/')}/metrics", timeout=30.0)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=30)
                else:
                    # Clean descendants left behind by a wrapper that exited
                    # without forwarding the termination request.
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            lease_record = lease_monitor.stop()
    finally:
        if lease_record is None:
            lease_record = lease_monitor.stop()
        if bootstrap_context is not None:
            bootstrap_context.cleanup()
    result = {
        "schema_version": 1,
        "command": command,
        "health": health,
        "warmup_requests": warmup_responses,
        "warmup_execution": warmup_execution,
        "timewarp_measurement_reset": measurement_reset,
        "timewarp_measurement_ended": measurement_ended,
        "timewarp_measurement_control": (
            str(timewarp_control_path) if timewarp_control_path.is_file() else None
        ),
        "workload_contract": workload_contract,
        "requests": responses,
        "request_execution": request_execution,
        "metrics": metrics,
        "device_preflight": device_preflight,
        "device_lease": lease_record,
        "evidence_eligible": not bool(lease_record["contaminated"]),
        "server_returncode": process.returncode,
        "wall_duration_ms": (time.monotonic_ns() - started_ns) / 1e6,
        "server_log": str(log_path),
    }
    (output / "workload.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if process.returncode not in {0, -15}:
        raise RuntimeError(f"standalone server cleanup failed: {process.returncode}")
    if lease_record["contaminated"]:
        raise RuntimeError(f"physical device lease was contaminated: {lease_record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
