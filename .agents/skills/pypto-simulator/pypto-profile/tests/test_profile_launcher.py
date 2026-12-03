from __future__ import annotations

import argparse
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "pypto-profile" / "scripts" / "run_serving_profile.py"
HOOK = ROOT / "pypto-profile" / "scripts" / "install_serving_profile_hook.py"


class ProfileLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("run_serving_profile", LAUNCHER)
        assert spec and spec.loader
        cls.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.launcher)

    def test_parses_positive_dispatch_ordinal(self) -> None:
        self.assertEqual(
            self.launcher._capture_dispatch("prefill_fwd=1"),
            ("prefill_fwd", 1),
        )

    def test_rejects_invalid_dispatch_ordinal(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError):
            self.launcher._capture_dispatch("decode_fwd=0")

    def test_device_process_parser_does_not_require_host_pid_namespace(self) -> None:
        output = (
            "Process id:987654321 Process name:                  Process memory(MB):50968\n"
        )
        completed = SimpleNamespace(returncode=0, stdout=output, stderr="")
        with mock.patch.object(self.launcher.subprocess, "run", return_value=completed):
            self.assertEqual(self.launcher._npu_processes(2), [987654321])

    def test_empty_device_preflight_requires_continuous_stability(self) -> None:
        process_samples = iter(([99], [], []))
        monotonic_samples = iter((0.0, 0.5, 1.0, 3.1))
        with mock.patch.object(
            self.launcher, "_npu_processes", side_effect=lambda _device: next(process_samples)
        ), mock.patch.object(
            self.launcher.time, "monotonic", side_effect=lambda: next(monotonic_samples)
        ), mock.patch.object(self.launcher.time, "sleep"):
            result = self.launcher._wait_for_empty_devices([2], 2.0)
        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["physical_devices"], [2])
        self.assertEqual(result["checks"], 3)

    def test_empty_device_preflight_timeout_fails_closed(self) -> None:
        monotonic_samples = iter((0.0, 1.0, 2.1))
        with mock.patch.object(
            self.launcher, "_npu_processes", return_value=[99]
        ), mock.patch.object(
            self.launcher.time, "monotonic", side_effect=lambda: next(monotonic_samples)
        ), mock.patch.object(self.launcher.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "timed out waiting"):
                self.launcher._wait_for_empty_devices([2], 60.0, 2.0)

    def test_pid_samples_record_transition_across_empty_sample(self) -> None:
        observed: set[int] = set()
        previous = None
        samples = []
        transitions = []
        for timestamp, pids in (("t1", [101]), ("t2", []), ("t3", [202])):
            sample, transition, previous = self.launcher._record_pid_sample(
                device=2,
                pids=pids,
                observed_pids=observed,
                previous_nonempty_pids=previous,
                timestamp=timestamp,
            )
            samples.append(sample)
            if transition is not None:
                transitions.append(transition)

        self.assertEqual(observed, {101, 202})
        self.assertEqual(samples[1], {"timestamp": "t2", "device": 2, "pids": []})
        self.assertEqual(
            transitions,
            [
                {
                    "timestamp": "t3",
                    "device": 2,
                    "previous_pids": [101],
                    "current_pids": [202],
                }
            ],
        )

    def test_rejects_invalid_ptoas_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(RuntimeError):
                self.launcher._validate_ptoas_root({"PTOAS_ROOT": temporary})

    def test_accepts_ptoas_bin_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "bin" / "ptoas"
            binary.parent.mkdir()
            binary.write_text("#!/bin/sh\n", encoding="ascii")
            binary.chmod(0o755)
            self.launcher._validate_ptoas_root({"PTOAS_ROOT": temporary})

    @staticmethod
    def _write_program_capture(
        root: Path, program: str, devices: list[int], ranks: list[int]
    ) -> None:
        program_dir = root / "build" / program
        program_dir.mkdir(parents=True)
        (program_dir / "distributed_meta.json").write_text(
            json.dumps({"distributed_config": {"device_ids": devices}}),
            encoding="ascii",
        )
        for rank in ranks:
            dispatch = program_dir / "dfx_outputs" / f"rank{rank}" / "d0"
            dispatch.mkdir(parents=True)
            (dispatch / "deps.json").write_text("{}", encoding="ascii")
            (dispatch / "chip_swimlane_records.json").write_text("{}", encoding="ascii")

    def test_single_rank_topology_needs_no_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_program_capture(root, "decode_fwd", [0], [0])
            audit = self.launcher._topology_audit(root, None)
            self.assertTrue(audit["supported"])
            self.assertFalse(audit["contract_required"])

    def test_topology_rejects_missing_complete_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_program_capture(root, "decode_fwd", [0], [])
            audit = self.launcher._topology_audit(root, None)
            self.assertFalse(audit["supported"])
            self.assertIn("no complete", audit["reason"])

    def test_multi_rank_topology_requires_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_program_capture(root, "decode_fwd", [0, 1], [0])
            audit = self.launcher._topology_audit(root, None)
            self.assertFalse(audit["supported"])
            self.assertIn("--topology-contract", audit["reason"])

    def test_multi_rank_topology_rejects_missing_rank_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_program_capture(root, "decode_fwd", [0, 1], [0])
            contract = root / "topology.json"
            contract.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "world_size": 2,
                        "programs": {
                            "decode_fwd": {
                                "placement": "all_ranks",
                                "expected_ranks": [0, 1],
                            }
                        },
                    }
                ),
                encoding="ascii",
            )
            audit = self.launcher._topology_audit(root, contract)
            self.assertFalse(audit["supported"])
            self.assertTrue(
                any(
                    "observed ranks [0] != expected ranks [0, 1]" in error
                    for error in audit["errors"]
                )
            )

    def test_multi_rank_topology_accepts_exact_rank_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_program_capture(root, "decode_fwd", [4, 6], [0, 1])
            contract = root / "topology.json"
            contract.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "world_size": 2,
                        "programs": {
                            "decode_fwd": {
                                "placement": "all_ranks",
                                "expected_ranks": [0, 1],
                            }
                        },
                    }
                ),
                encoding="ascii",
            )
            audit = self.launcher._topology_audit(root, contract)
            self.assertTrue(audit["supported"])
            self.assertEqual(audit["programs"]["decode_fwd"]["observed_ranks"], [0, 1])

    def test_profile_hook_can_skip_only_merged_visualization(self) -> None:
        from pypto.runtime import runner as runtime_runner

        original_generate = runtime_runner._generate_swimlane
        try:
            spec = importlib.util.spec_from_file_location("test_profile_skip_hook", HOOK)
            assert spec and spec.loader
            hook = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(hook)
            hook._configure_merged_swimlane(True)
            self.assertIsNot(runtime_runner._generate_swimlane, original_generate)
        finally:
            runtime_runner._generate_swimlane = original_generate

    def test_profile_hook_compiles_executable_child_artifacts(self) -> None:
        from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
        from pypto_serving.model.common.compiler.compiler import KernelCompiler
        from pypto_serving.model.common.executor import utils
        from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin

        original_compile = KernelCompiler.compile
        original_build_config = utils.build_pypto_run_config
        original_configure_rings = L3DispatchMixin._configure_l3_rings
        original_run_l3 = L3DispatchMixin._run_l3
        try:
            with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
                os.environ,
                {
                    "PYPTO_PROFILE_ARTIFACT_ROOT": temporary,
                    "PYPTO_PROFILE_SWIMLANE_LEVEL": "4",
                    "PYPTO_PROFILE_PROGRAMS": "prefill_fwd",
                    "PYPTO_PROFILE_CAPTURE_DISPATCHES": "{}",
                    "PYPTO_PROFILE_BYPASS_PROGRAMS": "",
                },
            ):
                spec = importlib.util.spec_from_file_location("test_profile_hook", HOOK)
                assert spec and spec.loader
                hook = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(hook)
                hook.install()

                config = utils.build_pypto_run_config(platform="a2a3", device_ids=[0])
                captured = {}

                class FakeJit:
                    def compile(self, *, config, **kwargs):
                        captured["config"] = config
                        captured["kwargs"] = kwargs
                        return object.__new__(DistributedCompiledProgram)

                result = KernelCompiler(run_config=config).compile(
                    "prefill_fwd", FakeJit(), marker="value"
                )
                self.assertFalse(captured["config"].codegen_only)
                self.assertEqual(captured["kwargs"], {"marker": "value"})
                self.assertEqual(result.name, "prefill_fwd")
                self.assertTrue(
                    str(captured["config"].save_kernels_dir).endswith("build/prefill_fwd")
                )
        finally:
            KernelCompiler.compile = original_compile
            utils.build_pypto_run_config = original_build_config
            L3DispatchMixin._configure_l3_rings = original_configure_rings
            L3DispatchMixin._run_l3 = original_run_l3


if __name__ == "__main__":
    unittest.main()
