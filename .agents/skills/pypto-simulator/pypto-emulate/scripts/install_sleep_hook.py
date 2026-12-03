#!/usr/bin/env python3
"""Install the strict a2a3 device replacement used by sleep mode.

The public contract is sleep: real a2a3 orchestration, device-side modeled
kernel replacement, and exact virtual memory reservations.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

_IMPL = Path(__file__).with_name("install_sleep_a2a3_impl.py").resolve()
_IMPL_MODULE: ModuleType | None = None
_TRANSLATED_PLAN: Path | None = None


class SleepHookError(RuntimeError):
    pass


def _load_impl() -> ModuleType:
    global _IMPL_MODULE
    if _IMPL_MODULE is None:
        spec = importlib.util.spec_from_file_location("pypto_sleep_a2a3_impl", _IMPL)
        if spec is None or spec.loader is None:
            raise SleepHookError(f"cannot load a2a3 sleep implementation: {_IMPL}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _IMPL_MODULE = module
    return _IMPL_MODULE


def _map_environment() -> None:
    mapping = {
        "PYPTO_SLEEP_PLAN": "PYPTO_NATIVE_DELAY_PLAN",
        "PYPTO_SLEEP_AUDIT": "PYPTO_NATIVE_DELAY_AUDIT",
        "PYPTO_SLEEP_MEMORY_PROFILE": "PYPTO_NATIVE_DELAY_MEMORY_PROFILE",
        "PYPTO_SLEEP_MEMORY_AUDIT": "PYPTO_NATIVE_DELAY_MEMORY_AUDIT",
        "PYPTO_SLEEP_VMEM_CONTROL": "PYPTO_NATIVE_DELAY_VMEM_CONTROL",
        "PYPTO_SLEEP_GRAPH_TIMING": "PYPTO_NATIVE_DELAY_GRAPH_TIMING",
        "PYPTO_SLEEP_STUB_CACHE": "PYPTO_NATIVE_DELAY_STUB_CACHE",
        "PYPTO_SLEEP_RUNTIME_LIB_DIR": "PYPTO_NATIVE_DELAY_RUNTIME_LIB_DIR",
    }
    plan_path = os.environ.get("PYPTO_SLEEP_PLAN", "").strip()
    if plan_path:
        plan_data = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        if plan_data.get("execution_mode") == "timewarp":
            plan_data = dict(plan_data)
            plan_data["execution_mode"] = "sleep"
            fd, translated_path = tempfile.mkstemp(prefix="pypto-timewarp-sleep-", suffix=".json")
            os.close(fd)
            translated = Path(translated_path)
            translated.write_text(json.dumps(plan_data), encoding="utf-8")
            global _TRANSLATED_PLAN
            _TRANSLATED_PLAN = translated
            atexit.register(translated.unlink, missing_ok=True)
            os.environ["PYPTO_SLEEP_PLAN"] = str(translated)

    for source, target in mapping.items():
        if source in os.environ:
            os.environ[target] = os.environ[source]
        else:
            os.environ.pop(target, None)
    os.environ["PYPTO_NATIVE_DELAY_ENABLE"] = "1"
    os.environ["PYPTO_NATIVE_DELAY_ZERO"] = os.environ.get("PYPTO_SLEEP_ZERO_DURATION", "0")


def install() -> None:
    _map_environment()
    try:
        _load_impl().install()
    except Exception as error:  # noqa: BLE001
        if isinstance(error, SleepHookError):
            raise
        raise SleepHookError(str(error)) from error


def __getattr__(name: str) -> Any:
    """Keep implementation helpers available to focused contract tests."""
    return getattr(_load_impl(), name)


if __name__ == "__main__":
    install()
