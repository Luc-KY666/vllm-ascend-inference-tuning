#!/usr/bin/env python3
"""Install model-adapter scheduler-step timing collection."""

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
    output_raw = os.environ.get("PYPTO_STEP_TIMING_PATH", "").strip()
    if not output_raw:
        raise RuntimeError("PYPTO_STEP_TIMING_PATH is required")
    adapter = load_bridge_module()
    if adapter is None:
        raise RuntimeError("scheduler-step timing requires an explicit model adapter")
    bridge = getattr(adapter, "install_step_timing", None)
    if not callable(bridge):
        raise RuntimeError("model adapter has no install_step_timing bridge")
    try:
        warmup_per_feature = int(
            os.environ.get("PYPTO_STEP_TIMING_WARMUP_PER_FEATURE", "0")
        )
    except ValueError as error:
        raise RuntimeError(
            "PYPTO_STEP_TIMING_WARMUP_PER_FEATURE must be an integer"
        ) from error
    if warmup_per_feature < 0:
        raise RuntimeError("PYPTO_STEP_TIMING_WARMUP_PER_FEATURE must be non-negative")
    bridge(Path(output_raw).resolve(), warmup_per_feature=warmup_per_feature)
    _INSTALLED = True


if __name__ == "__main__":
    install()
