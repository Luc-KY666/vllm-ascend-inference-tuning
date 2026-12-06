from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "pypto-timewarp" / "scripts"
BENCHMARK = ROOT / "pypto-emulate" / "scripts" / "run_streaming_benchmark.py"


def load(name: str):
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(f"test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TimewarpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = load("build_timewarp_plan.py")
        cls.clock_module = load("timekeeper.py")
        cls.hook = load("install_timewarp_hook.py")
        cls.launcher = load("run_timewarp_simulator.py")
        spec = importlib.util.spec_from_file_location("test_streaming_benchmark_clock", BENCHMARK)
        assert spec is not None and spec.loader is not None
        cls.benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.benchmark)

    def test_timekeeper_accepts_batched_output_rpc_connections(self) -> None:
        self.assertGreaterEqual(self.clock_module.TimeKeeperServer.request_queue_size, 64)

        models = {
            ("p", 1): {
                "program": "p",
                "func_id": 1,
                "duration_us": 5.0,
            },
            ("p", 2): {
                "program": "p",
                "func_id": 2,
                "duration_us": 3.0,
            },
        }
        tasks = [
            {
                "task_id": "1",
                "dependencies": [],
                "kernel_ids": [1, -1, -1],
                "block_num": 2,
            },
            {
                "task_id": "2",
                "dependencies": ["1"],
                "kernel_ids": [-1, 2, -1],
                "block_num": 1,
            },
        ]
        graph = self.builder._schedule_graph("p", tasks, models, clusters=1)
        self.assertEqual(graph["duration_us"], 13.0)
        self.assertEqual(graph["modeled_block_count"], 3)

    def test_analytical_scheduler_rejects_block_indexed_durations(self) -> None:
        models = {
            ("p", 1): {
                "program": "p",
                "func_id": 1,
                "duration_us": 5.0,
                "block_duration_us_by_subslot": {"AIC": [5.0, 7.0]},
            }
        }
        tasks = [
            {
                "task_id": "1",
                "dependencies": [],
                "kernel_ids": [1, -1, -1],
                "block_num": 2,
            }
        ]
        with self.assertRaisesRegex(ValueError, "block-indexed durations are forbidden"):
            self.builder._schedule_graph("p", tasks, models, clusters=1)

    def test_bqp_raw_and_projected_features_share_canonical_key(self) -> None:
        raw = {
            "program": "target",
            "phase": "decode",
            "tp_world_size": 2,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "request_bucket": 4,
            "effective_batch": 2,
            "decision_rows": 16,
            "prefill_chunk_limit": 32,
            "actual_rows": 2,
            "allocated_rows": 16,
            "max_request_tokens": 1,
            "max_position": 9,
            "slot_signature": [
                {
                    "slot_index": index,
                    "phase": "decode",
                    "token_count": 1,
                    "position": 8,
                    "end_position": 9,
                    "completes_prefill": False,
                    "sampling": "greedy",
                    "state_slot": index,
                }
                for index in range(2)
            ],
        }
        projected = {
            "program": "target",
            "phase": "decode",
            "tp_world_size": 2,
            "mtp_tokens": 0,
            "prefix_cache": False,
            "sampling": "greedy",
            "request_bucket": 4,
            "effective_batch": 2,
            "decision_rows": 16,
            "prefill_chunk_limit": 32,
            "shape_kind": "homogeneous",
            "tokens_per_slot": 1,
            "position": 8,
        }
        raw_key = self.builder._dispatch_feature_key(raw)
        projected_key = self.builder._dispatch_feature_key(projected)
        self.assertEqual(raw_key, projected_key)
        self.assertEqual(
            self.builder._dispatch_feature_key(dict(projected_key)), projected_key
        )

    def test_mixed_slot_signature_keeps_exact_raw_key(self) -> None:
        features = {
            "program": "target",
            "phase": "prefill",
            "effective_batch": 2,
            "actual_rows": 9,
            "allocated_rows": 16,
            "max_request_tokens": 8,
            "max_position": 8,
            "slot_signature": [
                {"token_count": 8, "position": 0, "state_slot": 0},
                {"token_count": 1, "position": 0, "state_slot": 1},
            ],
        }
        key = dict(self.builder._dispatch_feature_key(features))
        self.assertEqual(key["actual_rows"], 9)
        self.assertNotIn("bqp_query_tokens", key)

    def test_plan_builder_keeps_sleep_input_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            profile = Path(temporary) / "profile.json"
            profile.write_text(
                json.dumps(
                    {
                        "tasks": [
                            {
                                "task_id": "1",
                                "program": "p",
                                "features": {"capture_role": "request"},
                                "dependencies": [],
                                "kernel_ids": [1, -1, -1],
                                "block_num": 1,
                                "resource_shape": "AIC",
                            }
                        ]
                    }
                ),
                encoding="ascii",
            )
            sleep_plan = {
                "schema_version": 1,
                "execution_mode": "sleep",
                "backend": "a2a3",
                "coverage": {"runtime_stub_ready": True},
                "preferred_capture_roles": ["request"],
                "source_profile_manifests": [str(profile)],
                "kernel_models": [
                    {
                        "program": "p",
                        "func_id": 1,
                        "duration_us": 4.0,
                        "selected_capture_roles": ["request"],
                    }
                ],
            }
            result = self.builder.build_timewarp_plan(sleep_plan, 1)
            timing = Path(temporary) / "graph.jsonl"
            timing.write_text(
                '{"event":"sleep_graph_wall","program":"p","wall_us":6.0}\n'
                '{"event":"sleep_graph_wall","program":"p","wall_us":5.0}\n',
                encoding="ascii",
            )
            calibrated = self.builder.build_timewarp_plan(
                sleep_plan,
                1,
                graph_timing_path=timing,
                require_graph_timing=True,
                diagnostic_analytical_graph=True,
            )
        self.assertEqual(sleep_plan["execution_mode"], "sleep")
        self.assertEqual(result["execution_mode"], "timewarp")
        self.assertEqual(
            result["timewarp"]["execution_strategy"],
            "native_control_flow_causal_kernel_delay",
        )
        self.assertTrue(result["timewarp"]["acceptance_eligible"])
        self.assertFalse(result["timewarp"]["native_wall_timing_used"])
        self.assertEqual(result["timewarp"]["graph_models"][0]["duration_us"], 4.0)
        self.assertEqual(
            calibrated["timewarp"]["execution_strategy"],
            "diagnostic_zero_duration_analytical_graph",
        )
        self.assertFalse(calibrated["timewarp"]["acceptance_eligible"])
        self.assertEqual(calibrated["timewarp"]["graph_models"][0]["duration_us"], 5.5)
        self.assertEqual(calibrated["timewarp"]["graph_models"][0]["host_overhead_us"], 1.5)

    def test_graph_timing_is_feature_conditioned(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            profile = Path(temporary) / "profile.json"
            profile.write_text(
                json.dumps(
                    {
                        "tasks": [
                            {
                                "task_id": "1",
                                "program": "p",
                                "features": {
                                    "capture_role": "request",
                                    "active_batch": 1,
                                    "active_tokens": 2,
                                },
                                "dependencies": [],
                                "kernel_ids": [1, -1, -1],
                                "block_num": 1,
                            },
                            {
                                "task_id": "1",
                                "program": "p",
                                "features": {
                                    "capture_role": "request",
                                    "active_batch": 4,
                                    "active_tokens": 8,
                                },
                                "dependencies": [],
                                "kernel_ids": [1, -1, -1],
                                "block_num": 1,
                            },
                        ]
                    }
                ),
                encoding="ascii",
            )
            sleep_plan = {
                "schema_version": 1,
                "execution_mode": "sleep",
                "backend": "a2a3",
                "coverage": {"runtime_stub_ready": True},
                "source_profile_manifests": [str(profile)],
                "kernel_models": [
                    {
                        "program": "p",
                        "func_id": 1,
                        "duration_us": 4.0,
                        "selected_capture_roles": ["request"],
                        "feature_variants": [
                            {
                                "features": {"active_batch": 1, "active_tokens": 2},
                                "duration_us": 4.0,
                            },
                            {
                                "features": {"active_batch": 4, "active_tokens": 8},
                                "duration_us": 5.0,
                            },
                        ],
                    }
                ],
            }
            timing = Path(temporary) / "graph.jsonl"
            timing.write_text(
                "".join(
                    [
                        json.dumps(
                            {
                                "event": "sleep_graph_wall",
                                "program": "p",
                                "wall_us": 6.0,
                                "selected_features": {
                                    "active_batch": 1,
                                    "active_tokens": 2,
                                },
                            }
                        )
                        + "\n",
                        json.dumps(
                            {
                                "event": "sleep_graph_wall",
                                "program": "p",
                                "wall_us": 8.0,
                                "selected_features": {
                                    "active_batch": 4,
                                    "active_tokens": 8,
                                },
                            }
                        )
                        + "\n",
                    ]
                ),
                encoding="ascii",
            )
            result = self.builder.build_timewarp_plan(
                sleep_plan,
                1,
                graph_timing_path=timing,
                require_graph_timing=True,
                diagnostic_analytical_graph=True,
            )
        models = {
            tuple(sorted(model["features"].items())): model
            for model in result["timewarp"]["graph_models"]
        }
        self.assertEqual(models[(('active_batch', 1), ('active_tokens', 2))]["duration_us"], 6.0)
        self.assertEqual(models[(('active_batch', 4), ('active_tokens', 8))]["duration_us"], 8.0)

    def test_causal_plan_rejects_native_wall_timing(self) -> None:
        sleep_plan = {
            "schema_version": 1,
            "execution_mode": "sleep",
            "backend": "a2a3",
            "coverage": {"runtime_stub_ready": True},
        }
        with tempfile.TemporaryDirectory() as temporary:
            timing = Path(temporary) / "graph.jsonl"
            timing.write_text("{}\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "validation evidence only"):
                self.builder.build_timewarp_plan(
                    sleep_plan,
                    1,
                    graph_timing_path=timing,
                )

    def test_causal_strategy_keeps_kernel_delays_enabled(self) -> None:
        plan = {
            "timewarp": {
                "execution_strategy": "native_control_flow_causal_kernel_delay"
            }
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            self.hook._map_shared_environment(plan)
            self.assertEqual(os.environ["PYPTO_SLEEP_ZERO_DURATION"], "0")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.hook._map_shared_environment()
            self.assertEqual(os.environ["PYPTO_SLEEP_ZERO_DURATION"], "1")

    def test_step_timing_is_feature_conditioned_and_requires_three_samples(self) -> None:
        graph_models = [
            {
                "program": "model_fwd",
                "features": {"program": "target", "phase": "decode"},
                "duration_us": 40.0,
            },
            {
                "program": "packed_greedy_fwd",
                "features": {"program": "target", "phase": "decode"},
                "duration_us": 2.0,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            timing = Path(temporary) / "step.jsonl"
            records = [
                {
                    "wall_us": 5000.0,
                    "selected_features": {"program": "target", "phase": "decode"},
                    "measurement_eligible": False,
                },
                *[
                    {
                        "wall_us": value,
                        "selected_features": {"program": "target", "phase": "decode"},
                        "measurement_eligible": True,
                    }
                    for value in (50.0, 52.0, 51.0)
                ],
            ]
            timing.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="ascii",
            )
            models = self.builder._apply_step_timing_evidence(
                graph_models, timing, True
            )
            self.assertEqual(models[0]["duration_us"], 51.0)
            self.assertEqual(models[0]["graph_duration_us"], 42.0)
            self.assertEqual(models[0]["host_control_budget_us"], 9.0)
            self.assertEqual(models[0]["timing_sample_count"], 3)
            self.assertEqual(models[0]["timing_rejected_warmup_count"], 1)

            timing.write_text(
                "".join(json.dumps(record) + "\n" for record in records[:3]),
                encoding="ascii",
            )
            with self.assertRaisesRegex(ValueError, "at least 3 samples"):
                self.builder._apply_step_timing_evidence(graph_models, timing, True)

    def test_step_duration_advances_only_unelapsed_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock)
                before = keeper.begin_step("0:1")
                time.sleep(0.002)
                deadline = keeper.set_step_duration("0:1", 10_000_000)
                keeper.seal_step("0:1")
                delivered = keeper.wait_step("0:1", 1.0)
                self.assertGreaterEqual(deadline, before + 10_000_000)
                self.assertGreaterEqual(delivered, deadline)
                self.assertLess(clock.offset_ns(), 10_000_000)
                self.assertEqual(keeper.snapshot()["completed_steps"], 1)
                keeper.begin_measurement()
                snapshot = keeper.snapshot()
                self.assertEqual(snapshot["completed_steps"], 0)
                self.assertEqual(snapshot["deadline_overrun_count"], 0)
            finally:
                clock.close()

    def test_measurement_end_records_auditable_horizon(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trace = root / "trace.jsonl"
            clock = self.clock_module.SharedClock(root / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock, trace)
                begin = keeper.begin_measurement()
                end = keeper.end_measurement()
                self.assertGreaterEqual(end, begin)
                events = [json.loads(line) for line in trace.read_text().splitlines()]
                self.assertEqual(
                    [event["event"] for event in events],
                    ["timekeeper_start", "measurement_begin", "measurement_end"],
                )
                self.assertGreaterEqual(events[-1]["wall_ns"], events[-2]["wall_ns"])
                self.assertGreaterEqual(events[-1]["virtual_ns"], events[-2]["virtual_ns"])
            finally:
                clock.close()

    def test_shared_clock_advances_only_at_step_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock)
                before = clock.now_ns()
                keeper.begin_step("0:1")
                deadline = keeper.graph("0:1", "decode_fwd", 20_000_000)
                self.assertLess(clock.now_ns(), deadline)
                keeper.seal_step("0:1")
                delivered = keeper.wait_step("0:1", 1.0)
                self.assertGreaterEqual(delivered, deadline)
                self.assertGreaterEqual(delivered - before, 20_000_000)
                self.assertEqual(keeper.snapshot()["completed_steps"], 1)
            finally:
                clock.close()

    def test_deadline_slack_does_not_advance_virtual_clock(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock)
                keeper.begin_step("0:1")
                frontier = keeper.graph("0:1", "decode_fwd", 0, deadline_slack_ns=5_000_000)
                keeper.seal_step("0:1")
                time.sleep(0.001)
                delivered = keeper.wait_step("0:1", 1.0)
                self.assertGreaterEqual(delivered, frontier)
                self.assertEqual(clock.offset_ns(), 0)
                self.assertEqual(keeper.snapshot()["deadline_overrun_count"], 0)
            finally:
                clock.close()

        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock)
                keeper.begin_step("0:1")
                keeper.graph("0:1", "decode_fwd", 0)
                keeper.seal_step("0:1")
                time.sleep(0.002)
                keeper.wait_step("0:1", 1.0)
                snapshot = keeper.snapshot()
                self.assertEqual(snapshot["deadline_overrun_count"], 1)
                self.assertGreater(snapshot["deadline_overrun_total_ns"], 0)
                self.assertEqual(clock.offset_ns(), 0)
            finally:
                clock.close()

    def test_device_frontier_preserves_pipelined_step_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock)
                keeper.begin_step("0:1")
                first = keeper.graph("0:1", "decode_fwd", 5_000_000)
                keeper.begin_step("0:2")
                second = keeper.graph("0:2", "decode_fwd", 7_000_000)
                self.assertGreaterEqual(second - first, 7_000_000)
                keeper.seal_step("0:1")
                keeper.seal_step("0:2")
                self.assertGreaterEqual(keeper.wait_step("0:1", 1.0), first)
                self.assertGreaterEqual(keeper.wait_step("0:2", 1.0), second)
            finally:
                clock.close()

    def test_output_observer_gate_prevents_next_jump(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                keeper = self.clock_module.TimeKeeper(clock)
                keeper.output_expected()
                keeper.begin_step("0:2")
                deadline = keeper.graph("0:2", "decode_fwd", 200_000_000)
                keeper.seal_step("0:2")
                delivered: list[int] = []
                waiter = threading.Thread(
                    target=lambda: delivered.append(keeper.wait_step("0:2", 1.0))
                )
                waiter.start()
                time.sleep(0.02)
                self.assertTrue(waiter.is_alive())
                self.assertLess(clock.now_ns(), deadline)
                keeper.output_delivered()
                waiter.join(timeout=1.0)
                self.assertFalse(waiter.is_alive())
                self.assertGreaterEqual(delivered[0], deadline)
                snapshot = keeper.snapshot()
                self.assertEqual(snapshot["output_pending"], 0)
                self.assertEqual(snapshot["delivered_outputs"], 1)
            finally:
                clock.close()

    def test_streaming_benchmark_clock_is_explicit(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            wall_delta = abs(self.benchmark.benchmark_now() - time.perf_counter())
        self.assertLess(wall_delta, 0.01)
        with tempfile.TemporaryDirectory() as temporary:
            clock = self.clock_module.SharedClock(Path(temporary) / "clock", create=True)
            try:
                clock.write_offset_ns(50_000_000)
                self.benchmark._TIMEWARP_CLOCK = None
                with mock.patch.dict(
                    os.environ, {"PYPTO_TIMEWARP_CLOCK": clock.path}, clear=True
                ):
                    virtual_delta = self.benchmark.benchmark_now() - time.monotonic()
                self.assertGreater(virtual_delta, 0.04)
                self.assertLess(virtual_delta, 0.06)
            finally:
                if self.benchmark._TIMEWARP_CLOCK is not None:
                    self.benchmark._TIMEWARP_CLOCK.close()
                    self.benchmark._TIMEWARP_CLOCK = None
                clock.close()

    def test_timewarp_stub_has_no_wall_delay_and_keeps_control_output(self) -> None:
        fake_sleep = SimpleNamespace(
            _telemetry_source=lambda entry: "static void record_first_execution() {}",
            _control_source=lambda outputs: "  write_token();" if outputs else "",
        )
        source = self.hook._no_wait_stub_source(
            fake_sleep,
            {
                "program": "topk_select_fwd",
                "func_id": 1,
                "duration_us": 1000.0,
                "control_outputs": [{"strategy": "constant_token"}],
            },
        )
        self.assertIn("write_token()", source)
        self.assertNotIn("sleep_until", source)
        self.assertNotIn("runtime_delay_hook", source)

    def test_launcher_publishes_measurement_control_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control = root / "control.json"
            socket_path = root / "timekeeper.sock"
            with mock.patch.dict(
                os.environ,
                {"PYPTO_STANDALONE_TIMEWARP_CONTROL": str(control)},
                clear=True,
            ):
                self.assertEqual(
                    self.launcher._publish_measurement_control(socket_path), control
                )
            payload = json.loads(control.read_text(encoding="ascii"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["socket_path"], str(socket_path))
            self.assertFalse(control.with_suffix(".json.tmp").exists())

    def test_launcher_chains_existing_sitecustomize(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upstream = root / "sitecustomize.py"
            upstream.write_text("MARKER = True\n", encoding="ascii")
            source = self.launcher._previous_sitecustomize_bootstrap(
                os.pathsep.join((str(root / "missing"), str(root)))
            )
            self.assertIn(str(upstream.resolve()), source)
            self.assertIn("exec_module", source)
            self.assertEqual(
                self.launcher._previous_sitecustomize_bootstrap(str(root / "missing")),
                "",
            )

    def test_runtime_lib_dir_accepts_build_root_and_lib_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_root = root / "lib"
            runtime = library_root / "a2a3/onboard/tensormap_and_ringbuffer/libhost_runtime.so"
            runtime.parent.mkdir(parents=True)
            runtime.touch()
            self.assertEqual(self.launcher._resolve_runtime_lib_dir(root), library_root)
            self.assertEqual(self.launcher._resolve_runtime_lib_dir(library_root), library_root)
            with self.assertRaisesRegex(ValueError, "custom simulator runtime"):
                self.launcher._resolve_runtime_lib_dir(root / "missing")

    def test_timewarp_plan_validation_rejects_sleep_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "execution_mode": "sleep",
                        "backend": "a2a3",
                    }
                ),
                encoding="ascii",
            )
            with (
                mock.patch.dict(os.environ, {"PYPTO_TIMEWARP_PLAN": str(path)}, clear=True),
                self.assertRaisesRegex(self.hook.TimewarpHookError, "not an a2a3 timewarp"),
            ):
                self.hook._load_plan()


if __name__ == "__main__":
    unittest.main()
