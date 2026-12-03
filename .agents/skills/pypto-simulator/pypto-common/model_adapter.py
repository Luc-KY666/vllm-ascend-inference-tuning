"""Resolve model-specific serving runner hooks without hard-coding them in runtime hooks."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any


class ModelAdapterError(RuntimeError):
    pass


def load_bridge_module() -> ModuleType | None:
    """Load an optional standalone serving bridge selected by configuration."""
    module_name = os.environ.get("PYPTO_MODEL_ADAPTER_MODULE", "").strip()
    path_raw = os.environ.get("PYPTO_MODEL_ADAPTER_PATH", "").strip()
    if module_name and path_raw:
        raise ModelAdapterError(
            "set only one of PYPTO_MODEL_ADAPTER_MODULE or PYPTO_MODEL_ADAPTER_PATH"
        )
    if module_name:
        try:
            return importlib.import_module(module_name)
        except ImportError as error:
            raise ModelAdapterError(f"cannot import model adapter module {module_name}") from error
    if not path_raw:
        return None
    path = Path(path_raw).expanduser().resolve()
    if not path.is_file():
        raise ModelAdapterError(f"model adapter path does not exist: {path}")
    spec = importlib.util.spec_from_file_location("pypto_external_model_adapter", path)
    if spec is None or spec.loader is None:
        raise ModelAdapterError(f"cannot load model adapter path: {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # noqa: BLE001
        raise ModelAdapterError(f"cannot execute model adapter path: {path}") from error
    return module


def load_runner_class(model: dict[str, Any] | None = None) -> type[Any]:
    """Load the explicitly configured shared-serving runner class."""
    del model
    module_name = os.environ.get("PYPTO_MODEL_RUNNER_MODULE", "").strip()
    class_name = os.environ.get("PYPTO_MODEL_RUNNER_CLASS", "").strip()
    if not module_name or not class_name:
        raise ModelAdapterError(
            "shared-runner models require PYPTO_MODEL_RUNNER_MODULE and "
            "PYPTO_MODEL_RUNNER_CLASS"
        )
    try:
        module = importlib.import_module(module_name)
        runner = getattr(module, class_name)
    except (ImportError, AttributeError) as error:
        raise ModelAdapterError(
            f"cannot load model runner adapter {module_name}:{class_name}"
        ) from error
    if not isinstance(runner, type):
        raise ModelAdapterError(f"model runner adapter is not a class: {module_name}:{class_name}")
    return runner
