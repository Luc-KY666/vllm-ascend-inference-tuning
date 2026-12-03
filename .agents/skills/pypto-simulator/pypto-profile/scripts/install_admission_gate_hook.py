#!/usr/bin/env python3
"""Install a model-adapter profile admission gate."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

from model_adapter import load_bridge_module

_INSTALLED = False


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        serving_spec = importlib.util.find_spec("serving")
    except (ImportError, ValueError):
        serving_spec = None
    if serving_spec is None:
        return
    try:
        target = int(os.environ["PYPTO_PROFILE_ADMISSION_TARGET"])
        timeout_seconds = float(os.environ.get("PYPTO_PROFILE_ADMISSION_TIMEOUT_SECONDS", "60"))
        stabilization_seconds = float(
            os.environ.get("PYPTO_PROFILE_ADMISSION_STABILIZATION_SECONDS", "0")
        )
        repeat_raw = os.environ.get("PYPTO_PROFILE_ADMISSION_REPEAT", "0")
    except (KeyError, ValueError) as error:
        raise RuntimeError("profile admission target/timeout environment is invalid") from error
    if repeat_raw not in {"0", "1"}:
        raise RuntimeError("PYPTO_PROFILE_ADMISSION_REPEAT must be 0 or 1")
    if target < 2 or timeout_seconds <= 0 or stabilization_seconds < 0:
        raise RuntimeError(
            "profile admission target must be >=2, timeout must be positive, "
            "and stabilization must be non-negative"
        )
    adapter = load_bridge_module()
    if adapter is None:
        raise RuntimeError("profile admission gate requires an explicit model adapter")
    bridge = getattr(adapter, "install_admission_gate", None)
    if not callable(bridge):
        raise RuntimeError("model adapter has no install_admission_gate bridge")
    bridge(
        target,
        timeout_seconds=timeout_seconds,
        repeat=repeat_raw == "1",
        stabilization_seconds=stabilization_seconds,
    )
    _INSTALLED = True


if __name__ == "__main__":
    install()
