from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "pypto-emulate" / "scripts" / "install_sleep_a2a3_impl.py"
LAUNCHER = ROOT / "pypto-emulate" / "scripts" / "run_sleep_a2a3_impl.py"
VMEM_SOURCE = ROOT / "pypto-emulate" / "sleep_a2a3" / "virtual_memory_interposer.cpp"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registered_dispatch_allows_bounded_nearest_but_rejects_extrapolation() -> None:
    hook = _load(HOOK, "sleep_bounded_feature_dispatch_test")
    variants = [
        {"active_batch": 1, "active_tokens": 1},
        {"active_batch": 1, "active_tokens": 64},
        {"active_batch": 16, "active_tokens": 4096},
    ]

    selected, kind = hook._dispatch_variant_features(
        variants, {"active_batch": 1, "active_tokens": 32}
    )
    assert selected in variants[:2]
    assert kind == "bounded_nearest"

    selected, kind = hook._dispatch_variant_features(
        variants, {"active_batch": 1, "active_tokens": 4097}
    )
    assert selected is None
    assert kind == "extrapolation"


def test_registered_dispatch_rejects_ambiguous_exact_variants() -> None:
    hook = _load(HOOK, "sleep_ambiguous_feature_dispatch_test")
    selected, kind = hook._dispatch_variant_features(
        [
            {"active_batch": 1, "active_tokens": 8, "top_k": 1},
            {"active_batch": 1, "active_tokens": 8, "top_k": 8},
        ],
        {"active_batch": 1, "active_tokens": 8},
    )
    assert selected is None
    assert kind == "ambiguous"


def test_npu_telemetry_allows_startup_workers_but_rejects_resident_overlap() -> None:
    launcher = _load(LAUNCHER, "sleep_npu_contamination_test")
    peaks = [
        {"pid": 10, "names": [], "peak_memory_mb": 1000},
        {"pid": 20, "names": [], "peak_memory_mb": 200},
    ]
    startup_only = [
        {"processes": [{"pid": 10, "memory_mb": 100}, {"pid": 20, "memory_mb": 200}]},
        {"processes": [{"pid": 10, "memory_mb": 1000}]},
    ]
    resident_overlap = [
        {"processes": [{"pid": 10, "memory_mb": 1000}, {"pid": 20, "memory_mb": 100}]}
    ]

    assert launcher._resident_phase_contamination(startup_only, peaks) == (
        False,
        10,
        900,
    )
    assert launcher._resident_phase_contamination(resident_overlap, peaks) == (
        True,
        10,
        900,
    )


def test_graph_timing_hook_delegates_to_model_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = _load(HOOK, "sleep_graph_timing_test")
    calls: list[dict[str, object]] = []

    def install_sleep_graph_timing(**kwargs):
        calls.append(kwargs)

    adapter = types.SimpleNamespace(
        install_sleep_graph_timing=install_sleep_graph_timing
    )
    model_adapter = types.ModuleType("model_adapter")
    model_adapter.load_bridge_module = lambda: adapter
    monkeypatch.setitem(sys.modules, "model_adapter", model_adapter)
    output = tmp_path / "graph.jsonl"

    hook._install_graph_timing(output)

    assert len(calls) == 1
    assert calls[0]["path"] == output
    assert calls[0]["feature_program_values"] is hook._FEATURE_PROGRAM_VALUES
    assert calls[0]["select_features"] is hook._dispatch_variant_features


def test_device_stub_emits_controls() -> None:
    hook = _load(HOOK, "sleep_hook_test")
    entry = {
        "duration_us": 10.0,
        "control_outputs": [
            {
                "strategy": "constant_token",
                "arg_index": 1,
                "token_id": 2813,
                "padding_value": 0,
            }
        ],
    }

    source = hook._stub_source(entry, zero_duration=False)

    assert "get_sys_cnt() - started_at < 500ULL" in source
    assert "reinterpret_cast<__gm__ Tensor *>(args[1])" in source
    assert "= 2813;" in source
    assert "pipe_barrier(PIPE_ALL)" in source
    assert "sleep" not in source


def test_device_stub_uses_one_scalar_duration_for_every_logical_block() -> None:
    hook = _load(HOOK, "sleep_scalar_hook_test")
    entry = {"duration_us": 10.0, "control_outputs": []}

    aic_source = hook._stub_source(entry, zero_duration=False, core_type="aic")
    aiv_source = hook._stub_source(entry, zero_duration=False, core_type="aiv")

    assert "get_sys_cnt() - started_at < 500ULL" in aic_source
    assert "get_sys_cnt() - started_at < 500ULL" in aiv_source
    for source in (aic_source, aiv_source):
        assert "get_block_idx" not in source
        assert "get_block_num" not in source
        assert "duration_rank" not in source
        assert "task_token" not in source


def test_device_stub_rejects_block_indexed_durations() -> None:
    hook = _load(HOOK, "sleep_block_mapping_contract_test")

    with pytest.raises(hook.NativeDelayHookError, match="block-indexed durations are forbidden"):
        hook._stub_source(
            {
                "duration_us": 10.0,
                "block_duration_mapping": "block_index_order_statistic",
                "block_duration_us_by_subslot": {"AIV0": [2.0, 4.0]},
                "control_outputs": [],
            },
            zero_duration=False,
        )


def test_zero_duration_preserves_controls_without_delay() -> None:
    hook = _load(HOOK, "sleep_zero_hook_test")
    entry = {
        "duration_us": 10.0,
        "control_outputs": [
            {
                "strategy": "constant_token",
                "arg_index": 1,
                "token_id": 7,
                "padding_value": 0,
            }
        ],
    }

    source = hook._stub_source(entry, zero_duration=True)

    assert "get_sys_cnt" not in source
    assert "= 7;" in source


def test_fail_closed_stub_uses_nonempty_infinite_loop() -> None:
    hook = _load(HOOK, "sleep_fail_closed_noop_hook_test")

    source = hook._stub_source(
        {"duration_us": 0.0, "control_outputs": [], "fail_closed": True},
        zero_duration=False,
    )

    assert "for (;;)" in source
    assert '__asm__ volatile("nop" ::: "memory")' in source


def test_zero_duration_without_controls_emits_nonempty_timewarp_noop() -> None:
    hook = _load(HOOK, "sleep_zero_no_control_hook_test")

    source = hook._stub_source(
        {"duration_us": 10.0, "control_outputs": []}, zero_duration=True
    )

    assert '__asm__ volatile("nop" ::: "memory")' in source


def test_virtual_memory_interposer_reserves_va_without_physical_allocation() -> None:
    source = VMEM_SOURCE.read_text(encoding="ascii")

    assert "aclrtReserveMemAddress" in source
    assert "aclrtReleaseMemAddress" in source
    assert "aclrtMallocPhysical" not in source
    assert 'extern "C" int rtMalloc' in source
    assert 'extern "C" int rtFree' in source


def test_virtual_memory_controller_requires_consumed_one_shot_token(tmp_path: Path) -> None:
    hook = _load(HOOK, "sleep_virtual_memory_test")
    control = tmp_path / "control.bin"
    audit = tmp_path / "memory.jsonl"
    control.write_bytes(
        hook._VMEM_RECORD.pack(
            hook._VMEM_MAGIC,
            hook._VMEM_VERSION,
            hook._VMEM_IDLE,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            b"".ljust(32, b"\0"),
        )
    )
    controller = hook._VirtualMemoryController(control, audit)

    def consume() -> str:
        record = controller._decode(control.read_bytes())
        assert record["state"] == hook._VMEM_PENDING
        assert record["expected_bytes"] == 4096
        record.update(
            state=hook._VMEM_CONSUMED,
            virtual_address=0x400000,
            reserved_bytes=2 * 1024 * 1024,
            consumer_pid=os.getpid() + 1,
            error_code=0,
        )
        control.write_bytes(controller._encode(record))
        return "allocated"

    assert controller.allocate("weight_materialize", 4096, consume) == "allocated"
    event = json.loads(audit.read_text(encoding="ascii"))
    assert event["logical_bytes"] == 4096
    assert event["physical_backing_bytes"] == 0
    assert event["virtual_address"] == 0x400000
    assert controller._decode(control.read_bytes())["state"] == hook._VMEM_IDLE

    with pytest.raises(hook.NativeDelayHookError, match="token was not consumed"):
        controller.allocate("kv_materialize", 8192, lambda: "real allocation")


def test_native_virtual_memory_preserves_exact_logical_kv_capacity() -> None:
    hook = _load(HOOK, "sleep_exact_memory_test")
    total = 65_452_113_920
    non_kv = 39_577_563_136
    baseline = 39_155_604_908
    kv_bytes = 19_314_769_920
    profile = hook._MemoryProfile(
        {
            "schema_version": 1,
            "strict_ready": True,
            "support_domain": {"max_num_seqs": 16},
            "footprint_model": {
                "strict_ready": True,
                "native_total_bytes": total,
                "driver_visible_non_kv_bytes": non_kv,
            },
            "models": [
                {
                    "operation": "weight_materialize",
                    "strict_ready": True,
                    "points": [{"bytes": 29_540_610_048, "duration_us": 1.0}],
                },
                {
                    "operation": "kv_materialize",
                    "strict_ready": True,
                    "points": [{"bytes": kv_bytes, "duration_us": 1.0}],
                },
            ],
        }
    )

    assert profile.support_domain == {"max_num_seqs": 16}

    free_before, logical_total = hook._exact_memory_info(
        profile,
        actual_free=total - 10_000_000_000,
        actual_total=total,
        committed=baseline,
        baseline=baseline,
    )
    kv_budget = int(logical_total * 0.90 - (logical_total - free_before))
    assert kv_budget // 20_971_520 == 921

    free_after, _ = hook._exact_memory_info(
        profile,
        actual_free=total - 10_000_000_000,
        actual_total=total,
        committed=baseline + kv_bytes,
        baseline=baseline,
    )
    assert free_after == total - non_kv - kv_bytes

    simulator_overhead = 8_000_000_000
    separated_free, _ = hook._exact_memory_info(
        profile,
        actual_free=total - non_kv - simulator_overhead,
        actual_total=total,
        committed=baseline,
        baseline=baseline,
        excluded_physical_bytes=simulator_overhead,
    )
    assert separated_free == total - non_kv

    external_bytes = 1_000_000_000
    external_free, _ = hook._exact_memory_info(
        profile,
        actual_free=total - non_kv - simulator_overhead - external_bytes,
        actual_total=total,
        committed=baseline,
        baseline=baseline,
        excluded_physical_bytes=simulator_overhead,
    )
    assert external_free == total - non_kv - external_bytes

    with pytest.raises(hook.NativeDelayHookError, match="invalid excluded simulator"):
        hook._exact_memory_info(
            profile,
            actual_free=total - 1,
            actual_total=total,
            committed=baseline,
            baseline=baseline,
            excluded_physical_bytes=2,
        )


def test_standalone_device_preflight_parses_nested_server_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _load(LAUNCHER, "sleep_device_preflight_test")
    monkeypatch.setenv("PYPTO_MODEL_ADAPTER_PATH", "/adapter.py")
    monkeypatch.setattr(launcher, "_npu_process_memory", lambda device: [])
    command = ["python", "workload.py", "--", "run.sh", "--devices", "6,7"]
    record = launcher._empty_device_preflight(command)
    assert record is not None
    assert record["status"] == "empty"
    assert record["physical_devices"] == [6, 7]

    monkeypatch.setattr(
        launcher,
        "_npu_process_memory",
        lambda device: [{"pid": 123, "name": "external", "memory_mb": 1}]
        if device == 7
        else [],
    )
    with pytest.raises(RuntimeError, match="already occupied"):
        launcher._empty_device_preflight(command)


def test_memory_audit_requires_exact_weight_and_kv_totals(tmp_path: Path) -> None:
    launcher = _load(LAUNCHER, "sleep_memory_audit_test")
    audit = tmp_path / "memory.jsonl"
    records = [
        {
            "event": "sleep_virtual_allocation",
            "operation": operation,
            "logical_bytes": byte_count,
            "virtual_address": address,
            "reserved_address_bytes": byte_count + 4096,
            "physical_backing_bytes": 0,
        }
        for operation, byte_count, address in (
            ("weight_materialize", 100, 0x1000),
            ("kv_scratch", 20, 0x2000),
            ("kv_materialize", 200, 0x3000),
        )
    ]
    records.extend(
        {
            "schema_version": 1,
            "event": "sleep_memory_admission",
            "rank": rank,
            "accounting_policy": "separate_native_logical_from_simulator_physical",
            "native_logical_free_bytes": 1000,
            "required_future_bytes": 800,
            "simulator_physical_headroom_bytes": 500,
            "simulator_physical_overhead_bytes": 200,
        }
        for rank in (0, 1)
    )
    audit.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="ascii")

    summary = launcher._validate_memory_audit(
        audit,
        {"weight_materialize": 100, "kv_materialize": 200},
    )

    assert summary["physical_backing_bytes"] == 0
    assert [record["rank"] for record in summary["memory_admission"]] == [0, 1]
    assert summary["logical_bytes_by_operation"] == {
        "kv_materialize": 200,
        "kv_scratch": 20,
        "weight_materialize": 100,
    }

    records[2]["physical_backing_bytes"] = 1
    audit.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="ascii")
    with pytest.raises(RuntimeError, match="committed physical backing"):
        launcher._validate_memory_audit(
            audit,
            {"weight_materialize": 100, "kv_materialize": 200},
        )


def test_memory_audit_aggregates_adapter_lifecycle_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load(LAUNCHER, "sleep_split_memory_audit_test")
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        "def virtual_memory_operation_groups():\n"
        "    return {'weight_materialize': ['weights'], 'kv_materialize': ['state', 'kv']}\n"
        "def required_virtual_memory_operations():\n"
        "    return []\n",
        encoding="ascii",
    )
    monkeypatch.setenv("PYPTO_MODEL_ADAPTER_PATH", str(adapter))
    monkeypatch.delenv("PYPTO_MODEL_ADAPTER_MODULE", raising=False)
    audit = tmp_path / "memory-split.jsonl"
    records = [
        {
            "schema_version": 1,
            "event": "sleep_virtual_allocation",
            "operation": operation,
            "logical_bytes": byte_count,
            "virtual_address": address,
            "reserved_address_bytes": byte_count,
            "physical_backing_bytes": 0,
        }
        for operation, byte_count, address in (
            ("weights", 100, 0x1000),
            ("state", 80, 0x2000),
            ("kv", 120, 0x3000),
        )
    ]
    records.extend(
        {
            "schema_version": 1,
            "event": "sleep_memory_admission",
            "rank": rank,
            "accounting_policy": "separate_native_logical_from_simulator_physical",
            "native_logical_free_bytes": 1000,
            "required_future_bytes": 800,
            "simulator_physical_headroom_bytes": 500,
            "simulator_physical_overhead_bytes": 0,
        }
        for rank in (0, 1)
    )
    audit.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="ascii")
    summary = launcher._validate_memory_audit(
        audit, {"weight_materialize": 100, "kv_materialize": 200}
    )
    assert summary["logical_bytes_by_operation"] == {
        "kv": 120,
        "state": 80,
        "weights": 100,
    }
    records[1]["operation"] = "unknown"
    audit.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="ascii")
    with pytest.raises(RuntimeError, match="unknown operations|bytes mismatch"):
        launcher._validate_memory_audit(
            audit, {"weight_materialize": 100, "kv_materialize": 200}
        )


def test_npu_process_memory_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = _load(LAUNCHER, "sleep_memory_parser_test")
    output = """
    Process id:123 Process name:python3           Process memory(MB):4567
    Process id:890 Process name:VLLM::Worker_TP   Process memory(MB):12000
    """

    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *args, **kwargs: launcher.subprocess.CompletedProcess(
            args[0], 0, stdout=output, stderr=""
        ),
    )

    assert launcher._npu_process_memory(2) == [
        {"pid": 123, "name": "python3", "memory_mb": 4567},
        {"pid": 890, "name": "VLLM::Worker_TP", "memory_mb": 12000},
    ]


def test_audit_accepts_unregistered_unmodeled_func_ids(tmp_path: Path) -> None:
    launcher = _load(LAUNCHER, "sleep_launcher_test")
    audit = tmp_path / "audit.jsonl"
    records = [
        {
            "event": "sleep_callable_replaced",
            "program": "decode_fwd",
            "plan_sha256": "plan-sha",
            "zero_duration": True,
            "replacements": [{"func_id": 3, "modeled": True}],
            "unregistered_unmodeled_func_ids": [9],
        }
    ]
    audit.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    plan = {"kernel_models": [{"program": "decode_fwd", "func_id": 3}]}

    assert launcher._validate_audit(
        audit,
        plan,
        expected_plan_sha256="plan-sha",
        expected_zero_duration=True,
    ) == {"decode_fwd": 1}
