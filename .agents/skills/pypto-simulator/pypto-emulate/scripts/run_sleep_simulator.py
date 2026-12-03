#!/usr/bin/env python3
"""Run strict sleep replacement on the real a2a3 platform."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

_IMPL = Path(__file__).with_name("run_sleep_a2a3_impl.py").resolve()


def _load_impl():
    spec = importlib.util.spec_from_file_location("pypto_sleep_a2a3_launcher", _IMPL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load a2a3 sleep launcher: {_IMPL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--memory-profile", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--memory-audit", type=Path)
    parser.add_argument("--graph-timing", type=Path)
    parser.add_argument("--graph-model-plan", type=Path)
    parser.add_argument("--runtime-lib-dir", type=Path)
    parser.add_argument("--npu-memory-telemetry", type=Path)
    parser.add_argument("--npu-memory-device", type=int)
    parser.add_argument("--profile-output", type=Path)
    parser.add_argument("--profile-program", action="append", default=[])
    parser.add_argument("--profile-level", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--zero-duration", action="store_true")
    parser.add_argument("--no-strict", action="store_true", help="diagnostic-only: allow a non-strict replacement plan")
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("an a2a3 serving command is required after --")
    explicit_a2a3 = any(
        command[index : index + 2] == ["--platform", "a2a3"]
        for index in range(max(0, len(command) - 1))
    )
    standalone_adapter = bool(
        os.environ.get("PYPTO_MODEL_ADAPTER_MODULE", "").strip()
        or os.environ.get("PYPTO_MODEL_ADAPTER_PATH", "").strip()
    )
    if not explicit_a2a3 and not standalone_adapter:
        parser.error(
            "the child command must explicitly contain --platform a2a3 or use an explicit model adapter"
        )
    if args.npu_memory_telemetry is None and args.npu_memory_device is not None:
        parser.error("--npu-memory-device requires --npu-memory-telemetry")
    if args.npu_memory_telemetry is not None and args.npu_memory_device is None:
        parser.error("--npu-memory-telemetry requires --npu-memory-device")

    memory_audit = args.memory_audit
    with tempfile.TemporaryDirectory(prefix="pypto-sleep-a2a3-") as temporary:
        if memory_audit is None:
            memory_audit = Path(temporary) / "memory-audit.jsonl"
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        os.environ["PYPTO_NATIVE_DELAY_RUNTIME_LIB_DIR"] = (
            str(args.runtime_lib_dir.resolve()) if args.runtime_lib_dir else ""
        )
        translated = [
            "--plan", str(args.plan),
            "--audit", str(args.telemetry),
            "--memory-profile", str(args.memory_profile),
            "--memory-audit", str(memory_audit),
            "--profile-level", str(args.profile_level),
        ]
        if args.no_strict:
            translated.append("--no-strict")
        if args.zero_duration:
            translated.append("--zero-duration")
        if args.graph_timing is not None:
            translated.extend(("--graph-timing", str(args.graph_timing)))
        if args.graph_model_plan is not None:
            translated.extend(("--graph-model-plan", str(args.graph_model_plan)))
        if args.npu_memory_telemetry is not None:
            translated.extend((
                "--npu-memory-telemetry", str(args.npu_memory_telemetry),
                "--npu-memory-device", str(args.npu_memory_device),
            ))
        if args.profile_output is not None:
            translated.extend(("--profile-output", str(args.profile_output)))
            for program in args.profile_program:
                translated.extend(("--profile-program", program))
        module = _load_impl()
        previous = sys.argv
        try:
            sys.argv = [str(_IMPL), *translated, "--", *command]
            return int(module.main())
        finally:
            sys.argv = previous


if __name__ == "__main__":
    raise SystemExit(main())
