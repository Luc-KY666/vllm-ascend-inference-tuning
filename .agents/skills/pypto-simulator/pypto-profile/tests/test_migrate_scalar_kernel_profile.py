from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "pypto-profile" / "scripts" / "migrate_scalar_kernel_profile.py"


def _load():
    spec = importlib.util.spec_from_file_location("migrate_scalar_kernel_profile", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_migration_reuses_scalar_samples_and_discards_block_identity() -> None:
    module = _load()
    task = {
        "task_id": "caller-1",
        "kernel_ids": [-1, 7, -1],
        "kernel_names_by_subslot": {"AIV0": "linear"},
        "metadata": {
            "args": [
                {"idx": 0, "type": "OUTPUT_EXISTING", "shape": [16, 99]},
                {"idx": 1, "type": "INPUT", "shape": [16, 64]},
                {"idx": 2, "type": "INOUT", "shape": [99, 64]},
            ]
        },
    }
    legacy_signature = module._legacy_signature("linear", task)
    old_key = module._key(legacy_signature)
    migrated = module.migrate(
        {"tasks": [task]},
        {
            "schema_version": 1,
            "kind": "pypto_kernel_profile",
            "performance_contract": module.LEGACY_CONTRACT,
            "source": {"workload_id": "w1"},
            "kernel_samples": [
                {
                    "kernel_shape_key": old_key,
                    "signature": legacy_signature,
                    "duration_samples_us": [8.0, 10.0],
                    "block_duration_samples_us": [[4.0, 8.0], [5.0, 10.0]],
                    "observed_func_ids": [7],
                    "observed_subslots": ["AIV0"],
                    "observed_block_nums": [2],
                    "invocation_count": 2,
                    "example_task_ids": ["caller-1"],
                }
            ],
        },
        set(),
    )

    assert migrated["performance_contract"] == module.NEW_CONTRACT
    assert migrated["migration"]["anonymous_block_duration_samples_reused"] is True
    assert migrated["migration"]["block_indexed_samples_discarded"] is True
    sample = migrated["kernel_samples"][0]
    assert sample["signature"] == {
        "kernel_name": "linear",
        "ordered_input_shapes": [[16, 64], [99, 64]],
    }
    assert sample["duration_samples_us"] == [4.0, 8.0, 5.0, 10.0]
    assert "block_duration_samples_us" not in sample


def test_migration_can_reuse_launch_critical_maxima() -> None:
    module = _load()
    task = {
        "task_id": "caller-1",
        "kernel_ids": [-1, 7, -1],
        "kernel_names_by_subslot": {"AIV0": "linear"},
        "metadata": {
            "args": [
                {"idx": 0, "type": "OUTPUT_EXISTING", "shape": [16, 99]},
                {"idx": 1, "type": "INPUT", "shape": [16, 64]},
            ]
        },
    }
    signature = module._legacy_signature("linear", task)
    migrated = module.migrate(
        {"tasks": [task]},
        {
            "schema_version": 1,
            "kind": "pypto_kernel_profile",
            "performance_contract": module.LEGACY_CONTRACT,
            "source": {"workload_id": "w1"},
            "kernel_samples": [
                {
                    "kernel_shape_key": module._key(signature),
                    "signature": signature,
                    "duration_samples_us": [8.0, 10.0],
                    "block_duration_samples_us": [[4.0, 8.0], [5.0, 10.0]],
                    "observed_func_ids": [7],
                    "observed_subslots": ["AIV0"],
                    "invocation_count": 2,
                }
            ],
        },
        set(),
        "launch_max",
    )

    assert migrated["migration"]["duration_sample_source"] == "launch_max"
    assert migrated["migration"]["anonymous_block_duration_samples_reused"] is False
    assert migrated["migration"]["launch_max_samples_reused"] is True
    assert migrated["kernel_samples"][0]["duration_samples_us"] == [8.0, 10.0]


def test_migration_excludes_explicit_control_primitive() -> None:
    module = _load()
    task = {
        "task_id": "control-1",
        "kernel_ids": [-1, 9, -1],
        "kernel_names_by_subslot": {"AIV0": "tp_wait"},
        "metadata": {"args": [{"idx": 0, "type": "INOUT", "shape": [2, 1]}]},
    }
    signature = module._legacy_signature("tp_wait", task)
    migrated = module.migrate(
        {"tasks": [task]},
        {
            "schema_version": 1,
            "kind": "pypto_kernel_profile",
            "performance_contract": module.LEGACY_CONTRACT,
            "source": {"workload_id": "w1"},
            "kernel_samples": [
                {
                    "kernel_shape_key": module._key(signature),
                    "signature": signature,
                    "duration_samples_us": [10083.36],
                }
            ],
        },
        {"tp_wait"},
    )

    assert migrated["kernel_samples"] == []
    assert migrated["migration"]["excluded_kernel_names"] == ["tp_wait"]
    assert migrated["migration"]["excluded_kernel_sample_count"] == 1
