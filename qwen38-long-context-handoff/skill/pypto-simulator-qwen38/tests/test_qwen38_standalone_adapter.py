from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "qwen38_standalone_adapter.py"


class Qwen38StandaloneAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("qwen38_standalone_adapter_test", ADAPTER)
        assert spec and spec.loader
        cls.adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.adapter)

    def test_validate_request_payload_accepts_only_fixed_cell(self) -> None:
        accepted = {
            "model": "qwen3.8-27B",
            "prompt": "Hello",
            "max_tokens": 2,
            "temperature": 0,
            "ignore_eos": True,
        }
        self.assertIsNone(self.adapter.validate_request_payload(accepted))
        for update in (
            {"prompt": "Hello world"},
            {"max_tokens": 8},
            {"temperature": 0.8},
            {"ignore_eos": False},
            {"stream": True},
            {"stop": "x"},
        ):
            payload = {**accepted, **update}
            self.assertIsInstance(self.adapter.validate_request_payload(payload), str)

    def test_validate_request_payload_accepts_profile_bound_exact_cell(self) -> None:
        domain = {
            "effective_batch": 16,
            "prompt_tokens": 8,
            "output_tokens": 2,
        }
        accepted = {
            "model": "qwen3.8-27B",
            "prompt": [11] * 8,
            "max_tokens": 2,
            "temperature": 0,
            "ignore_eos": True,
        }
        self.assertIsNone(
            self.adapter.validate_request_payload(accepted, support_domain=domain)
        )
        rejected = {**accepted, "prompt": [11] * 7}
        self.assertIn(
            "8-token",
            self.adapter.validate_request_payload(rejected, support_domain=domain),
        )

        with mock.patch.dict(
            os.environ,
            {"PYPTO_QWEN38_SUPPORT_PROFILE": "b2-prompt8-output2-threshold32"},
        ):
            support = self.adapter._support_domain()
        self.assertEqual(support["effective_batch"], 2)
        self.assertEqual(support["long_prefill_token_threshold"], 32)
        self.assertEqual(support["prompt_tokens"], 8)

        metrics = self.adapter.extract_request_metrics(
            {
                "metrics": {
                    "ttft_ms": 50.0,
                    "tpot_ms": 20.0,
                    "output_tokens": 4,
                    "prompt_tokens": 8,
                },
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                "choices": [
                    {"token_ids": [11, 12, 13, 14], "finish_reason": "length"}
                ],
            },
            wall_duration_ms=115.0,
        )
        self.assertEqual(metrics["e2el_ms"], 110.0)
        self.assertEqual(metrics["token_ids"], [11, 12, 13, 14])
        self.assertEqual(metrics["e2el_boundary"], "request_submitted_to_last_token")

    def test_extract_request_metrics_rejects_missing_tpot_evidence(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "at least two output tokens"):
            self.adapter.extract_request_metrics(
                {
                    "metrics": {"ttft_ms": 50.0, "tpot_ms": None},
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    "choices": [{"token_ids": [11], "finish_reason": "length"}],
                },
                wall_duration_ms=55.0,
            )

    def test_memory_profile_identity_requires_exact_runtime_and_domain_contract(self) -> None:
        profile = SimpleNamespace(
            runtime_identity=dict(self.adapter._MEMORY_RUNTIME_IDENTITY),
            allocation_domains={
                "logical_extent_bytes_across_ranks": dict(
                    self.adapter._STATE_DOMAIN_BYTES_ACROSS_RANKS
                ),
                "runtime_policy_bytes_per_rank": {
                    "ring_heaps": [268435456] * 4,
                    "communication_live": 335544352,
                    "dynamic_scratch": 33472576,
                    "host_argument_staging": 696128,
                    "reset_staging_reserve": 335544352,
                    "native_future_margin": 1073741824,
                    "future_bytes_after_prepare": 1778999232,
                },
            },
        )
        self.adapter._validate_memory_profile_identity(profile)
        profile.runtime_identity["pypto_commit"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
            self.adapter._validate_memory_profile_identity(profile)

    def test_memory_profile_identity_rejects_domain_byte_drift(self) -> None:
        logical = dict(self.adapter._STATE_DOMAIN_BYTES_ACROSS_RANKS)
        logical["kv_key_pool"] += 2
        profile = SimpleNamespace(
            runtime_identity=dict(self.adapter._MEMORY_RUNTIME_IDENTITY),
            allocation_domains={
                "logical_extent_bytes_across_ranks": logical,
                "runtime_policy_bytes_per_rank": {
                    "ring_heaps": [268435456] * 4,
                    "communication_live": 335544352,
                    "dynamic_scratch": 33472576,
                    "host_argument_staging": 696128,
                    "reset_staging_reserve": 335544352,
                    "native_future_margin": 1073741824,
                    "future_bytes_after_prepare": 1778999232,
                },
            },
        )
        with self.assertRaisesRegex(RuntimeError, "allocation_domains.kv_key_pool"):
            self.adapter._validate_memory_profile_identity(profile)

    def test_separated_memory_accounting_excludes_only_simulator_physical_hbm(self) -> None:
        profile = SimpleNamespace(driver_visible_non_kv_bytes=1_800)
        captured = {}

        def exact_memory_info(profile, **kwargs):
            captured.update(kwargs)
            modeled_used = profile.driver_visible_non_kv_bytes + kwargs["committed"] - kwargs["baseline"]
            admission_physical = 24_000 - kwargs["excluded_physical_bytes"]
            return 65_000 - max(modeled_used, admission_physical), 65_000

        logical, accounting = self.adapter._separated_memory_info(
            profile,
            actual_free=41_000,
            actual_total=65_000,
            committed=100,
            baseline=100,
            exact_memory_info=exact_memory_info,
        )
        self.assertEqual(captured["excluded_physical_bytes"], 22_200)
        self.assertEqual(logical, (63_200, 65_000))
        self.assertEqual(accounting["simulator_physical_overhead_bytes"], 22_200)
        self.assertEqual(
            accounting["accounting_policy"],
            "separate_native_logical_from_simulator_physical",
        )

    def test_empty_device_preflight_contract_is_exact(self) -> None:
        previous = os.environ.get("PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT")
        try:
            os.environ["PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT"] = json.dumps(
                {
                    "schema_version": 1,
                    "status": "empty",
                    "physical_devices": [6, 7],
                }
            )
            self.assertEqual(self.adapter._empty_device_preflight(), [6, 7])
            os.environ["PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT"] = json.dumps(
                {
                    "schema_version": 1,
                    "status": "occupied",
                    "physical_devices": [6, 7],
                }
            )
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                self.adapter._empty_device_preflight()
        finally:
            if previous is None:
                os.environ.pop("PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT", None)
            else:
                os.environ["PYPTO_NATIVE_DELAY_DEVICE_PREFLIGHT"] = previous

    def test_device_lease_requires_one_process_per_preflight_device(self) -> None:
        one = SimpleNamespace(
            returncode=0,
            stdout="Process id:10 Process name:worker Process memory(MB):100\n",
        )
        with mock.patch("subprocess.run", side_effect=[one, one]):
            self.adapter._assert_exclusive_device_processes([6, 7])

        two = SimpleNamespace(
            returncode=0,
            stdout=(
                "Process id:10 Process name:worker Process memory(MB):100\n"
                "Process id:11 Process name:external Process memory(MB):200\n"
            ),
        )
        with mock.patch("subprocess.run", side_effect=[one, two]):
            with self.assertRaisesRegex(RuntimeError, "device lease changed"):
                self.adapter._assert_exclusive_device_processes([6, 7])

    def test_packed_decision_control_abi(self) -> None:
        task = {
            "args": [
                {"idx": 0, "type": "OUTPUT_EXISTING", "dtype": "FLOAT32", "shape": [16, 16]},
                {"idx": 1, "type": "INPUT", "dtype": "INT32", "shape": [16, 16]},
            ]
        }
        outputs = self.adapter.profile_control_outputs(task, "qwen_pack_local_decision")
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["record_fields"]["token_id"], 0)
        self.assertEqual(outputs[0]["record_fields"]["status"], 2)
        self.assertEqual(outputs[0]["owner"], "chip_rank")

    def test_control_abi_does_not_claim_other_tasks(self) -> None:
        task = {
            "args": [
                {"idx": 0, "type": "OUTPUT_EXISTING", "dtype": "FLOAT32", "shape": [16, 16]}
            ]
        }
        self.assertEqual(self.adapter.profile_control_outputs(task, "qwen_greedy_local_merge"), [])

    def test_child_program_names_follow_compiled_artifact_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("model_fwd", "packed_greedy_fwd"):
                child = root / "next_levels" / name
                child.mkdir(parents=True)
                (child / "kernel_config.py").write_text("KERNELS = []\n", encoding="ascii")
            ignored = root / "next_levels" / "cache"
            ignored.mkdir()
            program = SimpleNamespace(output_dir=str(root))
            self.assertEqual(
                self.adapter._child_program_names(program),
                ["model_fwd", "packed_greedy_fwd"],
            )

    def test_tp_task_replay_merges_paired_graph_durations_after_runtime_validation(self) -> None:
        records = {
            ("model", 0): {"called_offset_ns": 3, "horizon_ns": 999},
            ("model", 1): {"called_offset_ns": 5, "horizon_ns": 999},
            ("greedy", 0): {"called_offset_ns": 20, "horizon_ns": 999},
            ("greedy", 1): {"called_offset_ns": 21, "horizon_ns": 999},
        }
        duration, events = self.adapter._merge_tp_task_replay_records(
            {"model", "greedy"}, records, {"model": 100, "greedy": 10}
        )
        self.assertEqual(duration, 115)
        self.assertEqual(events, 2)

        with self.assertRaisesRegex(RuntimeError, "coverage"):
            self.adapter._merge_tp_task_replay_records(
                {"model", "greedy"}, records, {"model": 100}
            )

    def test_materialize_mutable_artifact_detaches_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "immutable"
            source.mkdir()
            (source / "payload").write_text("generated", encoding="ascii")
            target = root / "run" / "artifact"
            target.mkdir(parents=True)
            (target / "private-build-source").write_text("retained", encoding="ascii")

            class Handle:
                key = SimpleNamespace(digest="a" * 64)

                def materialize(self, directory):
                    self.assert_empty_directory(directory)
                    (directory / "payload").write_bytes((source / "payload").read_bytes())

                @staticmethod
                def assert_empty_directory(directory):
                    if not directory.is_dir() or any(directory.iterdir()):
                        raise AssertionError("materialize destination was not a new empty directory")

            class Program:
                def __init__(self):
                    self._output_dir = source
                    self._artifact_runtime = SimpleNamespace(
                        run_directory=target, handle=Handle()
                    )

                @property
                def output_dir(self):
                    return self._output_dir

            program = Program()
            results = []
            errors = []

            def materialize():
                try:
                    results.append(self.adapter._materialize_mutable_artifact(program))
                except Exception as exc:  # pragma: no cover - asserted below
                    errors.append(exc)

            threads = [threading.Thread(target=materialize) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(errors, [])
            self.assertEqual(len(set(results)), 1)
            materialized = results[0]
            self.assertEqual(materialized.parent, target)
            self.assertTrue(materialized.name.startswith("simulator-materialized-aaaaaaaaaaaaaaaa-"))
            self.assertEqual(program.output_dir, materialized)
            self.assertIsNone(program._artifact_runtime)
            self.assertEqual(
                self.adapter._materialize_mutable_artifact(program), materialized
            )
            self.assertEqual((materialized / "payload").read_text(encoding="ascii"), "generated")

            second_program = Program()
            second = self.adapter._materialize_mutable_artifact(second_program)
            self.assertNotEqual(second, materialized)
            self.assertEqual(second.parent, target)
            self.assertEqual((second / "payload").read_text(encoding="ascii"), "generated")
            self.assertEqual(
                (target / "private-build-source").read_text(encoding="ascii"), "retained"
            )
            self.assertEqual((source / "payload").read_text(encoding="ascii"), "generated")

    def test_program_label_does_not_mutate_immutable_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child = root / "next_levels" / "model_fwd"
            child.mkdir(parents=True)
            (root / "artifact_manifest.json").write_text("{}\n", encoding="ascii")
            program = SimpleNamespace(output_dir=str(root))
            self.adapter._label_program(program, "target")
            self.assertEqual(self.adapter._program_name(program), "target")
            self.assertFalse((root / "dispatch_program.json").exists())
            self.assertFalse((child / "dispatch_program.json").exists())

    def test_program_label_writes_sidecars_for_mutable_profile_build(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child = root / "next_levels" / "model_fwd"
            child.mkdir(parents=True)
            program = SimpleNamespace(output_dir=str(root))
            self.adapter._label_program(program, "target")
            self.assertTrue((root / "dispatch_program.json").is_file())
            self.assertTrue((child / "dispatch_program.json").is_file())

    def test_request_control_evidence_overrides_default_token(self) -> None:
        task = {
            "task_name": "qwen_greedy_local_merge",
            "metadata": {"chip_rank": 0},
        }
        evidence = {
            "schema_version": 1,
            "kind": "fixed_token",
            "token_id": 353,
            "dispatch_ordinal": 2,
            "source_workload": "/evidence/workload.json",
        }
        self.adapter.apply_profile_control_evidence([task], evidence)
        directives = self.adapter.simulation_control_directives(task, 1)
        self.assertEqual(directives[0]["token_id"], 353)
        self.assertEqual(directives[0]["score"], 1.0)

    def test_step_timing_records_runner_wall_and_exact_features(self) -> None:
        adapter = self.adapter

        class FakeRunner:
            def __init__(self) -> None:
                self.settings = SimpleNamespace(speculative_tokens=0, prefix_cache=False)

            @staticmethod
            def _bucket(value):
                return 1

            @staticmethod
            def _row_buckets(value):
                return range(16, 65, 16)

            def _execute_model(self, kind, slots, sequences, positions):
                return "model-result"

            def run_batch(self, slots):
                return self._execute_model("target", slots, [[11]], [0])

        serving = types.ModuleType("serving")
        serving.__path__ = []
        runtime = types.ModuleType("serving.runtime")
        runtime.TensorParallelRunner = FakeRunner
        slot = SimpleNamespace(
            phase="prefill",
            token_ids=[11],
            request=SimpleNamespace(sampling=SimpleNamespace(temperature=0.0)),
        )
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
            sys.modules, {"serving": serving, "serving.runtime": runtime}
        ):
            output = Path(temporary) / "steps.jsonl"
            adapter.install_step_timing(output, warmup_per_feature=1)
            self.assertEqual(FakeRunner().run_batch([slot]), "model-result")
            record = json.loads(output.read_text(encoding="ascii"))
        self.assertEqual(record["evidence_kind"], "native_runner_run_batch_wall")
        self.assertEqual(record["feature_ordinal"], 1)
        self.assertFalse(record["measurement_eligible"])
        self.assertEqual(record["selected_features"]["phase"], "prefill")
        self.assertEqual(record["batch_shape_schema"], 2)
        self.assertEqual(
            record["slot_signature"],
            [
                {
                    "completes_prefill": False,
                    "end_position": 1,
                    "phase": "prefill",
                    "position": 0,
                    "sampling": "greedy",
                    "slot_index": 0,
                    "state_slot": None,
                    "token_count": 1,
                }
            ],
        )
        self.assertGreater(record["wall_us"], 0)

    def test_v2_feature_identity_includes_ordered_slot_signature(self) -> None:
        requests = {
            "first": {"slot": 3},
            "second": {"slot": 7},
        }
        runner = SimpleNamespace(
            settings=SimpleNamespace(
                speculative_tokens=0, prefix_cache=False, max_model_len=512
            ),
            chunk_threshold=32,
            requests=requests,
            _bucket=lambda count: 4,
            _row_buckets=lambda batch: range(16, 65, 16),
        )
        slots = [
            SimpleNamespace(
                phase="prefill",
                token_ids=[1, 2, 3],
                completes_prefill=True,
                request=SimpleNamespace(
                    request_id="first",
                    sampling=SimpleNamespace(temperature=0.0),
                ),
            ),
            SimpleNamespace(
                phase="decode",
                token_ids=[4],
                completes_prefill=False,
                request=SimpleNamespace(
                    request_id="second",
                    sampling=SimpleNamespace(temperature=0.0),
                ),
            ),
        ]
        with mock.patch.dict(
            os.environ, {"PYPTO_QWEN38_BATCH_SHAPE_IDENTITY": "v2"}
        ):
            features = self.adapter._model_features(
                runner, "target", slots, [[1, 2, 3], [4]], [0, 31]
            )
        self.assertEqual(features["batch_shape_schema"], 2)
        self.assertEqual(features["phase"], "mixed")
        self.assertEqual(features["actual_rows"], 4)
        self.assertEqual(
            [(row["phase"], row["token_count"], row["position"], row["state_slot"])
             for row in features["slot_signature"]],
            [("prefill", 3, 0, 3), ("decode", 1, 31, 7)],
        )

    def test_latency_projection_accepts_only_lossless_homogeneous_shape(self) -> None:
        exact = {
            "program": "target",
            "tp_world_size": 2,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "phase": "prefill",
            "request_bucket": 4,
            "effective_batch": 2,
            "actual_rows": 16,
            "allocated_rows": 16,
            "max_request_tokens": 8,
            "max_position": 8,
            "decision_rows": 16,
            "prefill_chunk_limit": 32,
            "batch_shape_schema": 2,
            "slot_signature": [
                {
                    "slot_index": index,
                    "phase": "prefill",
                    "token_count": 8,
                    "position": 0,
                    "end_position": 8,
                    "completes_prefill": True,
                    "sampling": "greedy",
                    "state_slot": index,
                }
                for index in range(2)
            ],
        }
        projected = {
            name: exact[name]
            for name in (
                "program",
                "tp_world_size",
                "mtp_tokens",
                "prefix_cache",
                "sampling",
                "phase",
                "request_bucket",
                "effective_batch",
                "decision_rows",
                "prefill_chunk_limit",
            )
        }
        projected.update(
            {
                "shape_kind": "homogeneous",
                "tokens_per_slot": 8,
                "position": 0,
                "kv_block_count": 1,
                "completes_prefill": True,
                "state_slot_layout": "dense_zero_based",
            }
        )
        self.assertIsNone(
            self.adapter.validate_latency_feature_projection(exact, projected)
        )
        self.assertEqual(self.adapter.project_runtime_features(exact), projected)
        incomplete = {
            **exact,
            "slot_signature": [
                {**row, "completes_prefill": False}
                for row in exact["slot_signature"]
            ],
        }
        self.assertEqual(
            self.adapter.normalize_sleep_features("model_fwd", exact),
            self.adapter.normalize_sleep_features("model_fwd", incomplete),
        )
        self.assertNotIn(
            "completes_prefill",
            self.adapter.normalize_sleep_features("model_fwd", exact),
        )
        ragged = {
            **exact,
            "slot_signature": [
                exact["slot_signature"][0],
                {**exact["slot_signature"][1], "token_count": 5, "end_position": 5},
            ],
        }
        self.assertEqual(self.adapter.project_runtime_features(ragged), ragged)
        invalid = {**projected, "tokens_per_slot": 7}
        self.assertIn(
            "slot signature",
            self.adapter.validate_latency_feature_projection(exact, invalid),
        )
        self.assertIsNone(
            self.adapter.validate_simulation_feature_variant("model_fwd", projected)
        )
        self.assertIsNone(
            self.adapter.validate_simulation_feature_variant(
                "packed_greedy_fwd", projected
            )
        )
        self.assertIn(
            "KV block count",
            self.adapter.validate_simulation_feature_variant(
                "model_fwd", {**projected, "kv_block_count": 2}
            ),
        )
        self.assertIn(
            "out of range",
            self.adapter.validate_simulation_feature_variant(
                "model_fwd", {**projected, "position": 510}
            ),
        )
        timewarp = self.adapter._project_timewarp_bqp_features(exact)
        self.assertEqual(timewarp["bqp_query_tokens"], 8)
        self.assertEqual(timewarp["bqp_position"], 0)
        self.assertNotIn("slot_signature", timewarp)
        permuted = {
            **exact,
            "slot_signature": list(reversed(exact["slot_signature"])),
        }
        with self.assertRaisesRegex(RuntimeError, "dense-zero-based"):
            self.adapter._project_timewarp_bqp_features(permuted)

    def test_required_latency_context_kernels_are_declared(self) -> None:
        required = self.adapter.required_latency_context_kernels()
        self.assertIn("qwen_paged_attention_aic", required)
        self.assertIn("qwen_paged_attention_aiv", required)
        self.assertIn("tp_wait", required)
        self.assertIn("tp_reduce_0", required)

        exact = {
            "phase": "prefill",
            "slot_signature": [
                {
                    "slot_index": index,
                    "token_count": 2_048,
                    "position": 14_368,
                }
                for index in range(2)
            ],
        }
        expected = {
            "phase": "prefill",
            "slot_token_positions": [[2_048, 14_368], [2_048, 14_368]],
        }
        self.assertEqual(
            self.adapter.kernel_latency_context("qwen_paged_attention_aiv", exact),
            expected,
        )
        self.assertEqual(
            self.adapter.kernel_latency_context("qwen_paged_attention_aic", exact),
            expected,
        )
        self.assertEqual(
            self.adapter.kernel_latency_context("tp_wait", exact),
            expected,
        )
        self.assertIsNone(
            self.adapter.kernel_latency_context("qwen_batched_linear_m64", exact)
        )

    def test_admission_gate_releases_only_after_exact_staged_target(self) -> None:
        class FakeScheduler:
            def __init__(self) -> None:
                self.pending = []
                self.staged = []
                self.lock = threading.Lock()
                self.original_steps = 0
                self.traces = []

            def _stage_pending(self):
                self.pending.extend(self.staged)
                count = len(self.staged)
                self.staged.clear()
                return count

            def _trace(self, name, **fields):
                self.traces.append((name, fields))

            def _step(self):
                self.original_steps += 1
                return self.original_steps

        serving = types.ModuleType("serving")
        serving.__path__ = []
        schedule = types.ModuleType("serving.schedule")
        schedule.Scheduler = FakeScheduler
        with mock.patch.dict(
            sys.modules, {"serving": serving, "serving.schedule": schedule}
        ):
            self.adapter.install_admission_gate(2, timeout_seconds=1.0)
            scheduler = FakeScheduler()
            scheduler.staged.append("one")
            self.assertIsNone(scheduler._step())
            self.assertEqual(scheduler.original_steps, 0)
            scheduler.staged.append("two")
            self.assertEqual(scheduler._step(), 1)
            self.assertEqual(scheduler._step(), 2)
        self.assertEqual(scheduler.traces[0][0], "profile_admission_gate_released")
        self.assertEqual(scheduler.traces[0][1], {"target": 2, "staged": 2})

    def test_admission_gate_stabilizes_and_collects_the_complete_wave(self) -> None:
        class FakeScheduler:
            def __init__(self) -> None:
                self.pending = []
                self.staged = []
                self.lock = threading.Lock()
                self.original_steps = 0
                self.traces = []

            def _stage_pending(self):
                self.pending.extend(self.staged)
                count = len(self.staged)
                self.staged.clear()
                return count

            def _trace(self, name, **fields):
                self.traces.append((name, fields))

            def _step(self):
                self.original_steps += 1
                return self.original_steps

        serving = types.ModuleType("serving")
        serving.__path__ = []
        schedule = types.ModuleType("serving.schedule")
        schedule.Scheduler = FakeScheduler
        with mock.patch.dict(
            sys.modules, {"serving": serving, "serving.schedule": schedule}
        ), mock.patch.object(
            self.adapter.time, "monotonic", side_effect=[100.0, 100.1]
        ), mock.patch.object(self.adapter.time, "sleep"):
            self.adapter.install_admission_gate(
                2,
                timeout_seconds=1.0,
                stabilization_seconds=0.05,
            )
            scheduler = FakeScheduler()
            scheduler.staged.extend(("one", "two"))
            self.assertIsNone(scheduler._step())
            scheduler.staged.extend(("three", "four"))
            self.assertEqual(scheduler._step(), 1)
        self.assertEqual(len(scheduler.pending), 4)
        self.assertEqual(
            scheduler.traces,
            [
                (
                    "profile_admission_gate_released",
                    {"target": 2, "staged": 4, "stabilization_seconds": 0.05},
                )
            ],
        )

    def test_repeated_admission_gate_rearms_only_after_active_wave_finishes(self) -> None:
        class FakeScheduler:
            def __init__(self) -> None:
                self.pending = []
                self.staged = []
                self.active = []
                self.lock = threading.Lock()
                self.original_steps = 0
                self.traces = []

            def _stage_pending(self):
                self.pending.extend(self.staged)
                count = len(self.staged)
                self.staged.clear()
                return count

            def _trace(self, name, **fields):
                self.traces.append((name, fields))

            def _step(self):
                self.original_steps += 1
                return self.original_steps

        serving = types.ModuleType("serving")
        serving.__path__ = []
        schedule = types.ModuleType("serving.schedule")
        schedule.Scheduler = FakeScheduler
        with mock.patch.dict(
            sys.modules, {"serving": serving, "serving.schedule": schedule}
        ):
            self.adapter.install_admission_gate(2, timeout_seconds=1.0, repeat=True)
            scheduler = FakeScheduler()
            scheduler.staged.extend(("wave1-a", "wave1-b"))
            self.assertEqual(scheduler._step(), 1)
            scheduler.active.append("wave1")
            self.assertEqual(scheduler._step(), 2)
            scheduler.active.clear()
            scheduler.pending.clear()
            scheduler.staged.append("wave2-a")
            self.assertIsNone(scheduler._step())
            scheduler.staged.append("wave2-b")
            self.assertEqual(scheduler._step(), 3)
        self.assertEqual(
            [name for name, _fields in scheduler.traces],
            ["profile_admission_gate_released", "profile_admission_gate_released"],
        )

    def test_causal_runtime_merge_preserves_tp_pair_and_child_order(self) -> None:
        records = {
            ("model_fwd", 0): {"called_offset_ns": 100, "horizon_ns": 1_000},
            ("model_fwd", 1): {"called_offset_ns": 150, "horizon_ns": 1_100},
            ("packed_greedy_fwd", 0): {
                "called_offset_ns": 300,
                "horizon_ns": 200,
            },
            ("packed_greedy_fwd", 1): {
                "called_offset_ns": 350,
                "horizon_ns": 250,
            },
        }
        duration, events = self.adapter._merge_causal_runtime_records(
            {"model_fwd", "packed_greedy_fwd"}, records
        )
        self.assertEqual(duration, 1_500)
        self.assertEqual(events, 2)

    def test_causal_runtime_merge_fails_closed_on_missing_rank(self) -> None:
        records = {
            ("model_fwd", 0): {"called_offset_ns": 100, "horizon_ns": 1_000},
        }
        with self.assertRaisesRegex(RuntimeError, "coverage mismatch"):
            self.adapter._merge_causal_runtime_records({"model_fwd"}, records)

    def test_target_features_are_derived_from_runtime_state(self) -> None:
        runner = SimpleNamespace(
            settings=SimpleNamespace(speculative_tokens=0, prefix_cache=False),
            _bucket=lambda value: 1,
            _row_buckets=lambda value: range(16, 65, 16),
        )
        sampling = SimpleNamespace(temperature=0.0)
        slot = SimpleNamespace(
            phase="prefill",
            token_ids=[11],
            request=SimpleNamespace(sampling=sampling),
        )
        features = self.adapter._model_features(runner, "target", [slot], [[11]], [0])
        self.assertEqual(features["phase"], "prefill")
        self.assertEqual(features["actual_rows"], 1)
        self.assertEqual(features["allocated_rows"], 16)
        self.assertEqual(features["decision_rows"], 16)
        self.assertEqual(features["tp_world_size"], 2)


if __name__ == "__main__":
    unittest.main()
