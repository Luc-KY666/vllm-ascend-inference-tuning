from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "pypto-emulate" / "scripts" / "run_streaming_benchmark.py"
BUILDER = ROOT / "pypto-profile" / "scripts" / "build_traffic_evidence.py"
MATERIALIZER = ROOT / "pypto-profile" / "scripts" / "materialize_standalone_traffic.py"
RECORDER = ROOT / "pypto-profile" / "scripts" / "record_native_traffic_run.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrafficEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.benchmark = load_module("traffic_contract_benchmark", BENCHMARK)
        cls.builder = load_module("traffic_evidence_builder", BUILDER)
        cls.materializer = load_module("traffic_materializer", MATERIALIZER)
        cls.recorder = load_module("native_traffic_recorder", RECORDER)

    def _contract(self) -> dict:
        manifest = {
            "schema_version": 1,
            "seed": 9,
            "warmup_rounds": 0,
            "measure_rounds": 1,
            "cases": [
                {
                    "id": "mixed",
                    "requests": 2,
                    "concurrency": 2,
                    "request_shapes": [
                        {"input_tokens": 8, "output_tokens": 2},
                        {"input_tokens": 32, "output_tokens": 4},
                    ],
                    "arrival": {"mode": "wave"},
                }
            ],
        }
        return self.benchmark.build_workload_contract(manifest, "a" * 64)

    def _write_run(
        self, root: Path, contract: dict, index: int, feature: dict
    ) -> Path:
        run = root / f"run-{index}"
        run.mkdir()
        workload = run / "workload.json"
        workload.write_text(
            json.dumps(
                {
                    "run": index,
                    "workload_contract": {
                        "workload_contract_sha256": contract["workload_contract_sha256"],
                        "manifest_sha256": contract["manifest_sha256"],
                    },
                }
            ),
            encoding="ascii",
        )
        timing = run / "step-timing.jsonl"
        timing.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "evidence_kind": "native_runner_run_batch_wall",
                    "selected_features": feature,
                    "wall_us": 10.0,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="ascii",
        )
        record = run / "native-run.json"
        record.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "kind": "pypto_native_traffic_run",
                    "id": f"run-{index}",
                    "workload_contract_sha256": contract["workload_contract_sha256"],
                    "manifest_sha256": contract["manifest_sha256"],
                    "lease_clean": True,
                    "exact_completion": True,
                    "workload": {"path": str(workload), "sha256": sha256(workload)},
                    "step_timing": {"path": str(timing), "sha256": sha256(timing)},
                }
            ),
            encoding="ascii",
        )
        return record

    def test_native_run_recorder_derives_clean_exact_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = self._contract()
            contract_path = root / "contract.json"
            contract_path.write_text(json.dumps(contract), encoding="ascii")
            workload_path = root / "workload.json"
            workload_path.write_text(
                json.dumps(
                    {
                        "workload_contract": {
                            "workload_contract_sha256": contract["workload_contract_sha256"],
                            "manifest_sha256": contract["manifest_sha256"],
                        },
                        "device_lease": {
                            "contaminated": False,
                            "physical_devices": [0, 1],
                        },
                        "evidence_eligible": True,
                        "server_returncode": -15,
                        "warmup_requests": [],
                        "requests": [
                            {
                                "request": {"prompt": [11] * 8, "max_tokens": 2},
                                "response": {
                                    "usage": {
                                        "prompt_tokens": 8,
                                        "completion_tokens": 2,
                                    },
                                    "choices": [{"finish_reason": "length"}],
                                },
                            }
                        ],
                    }
                ),
                encoding="ascii",
            )
            timing_path = root / "step-timing.jsonl"
            timing_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "evidence_kind": "native_runner_run_batch_wall",
                        "selected_features": {
                            "phase": "prefill",
                            "actual_rows": 8,
                        },
                    }
                )
                + "\n",
                encoding="ascii",
            )
            output = root / "native-run.json"
            argv = [
                "record_native_traffic_run.py",
                "--id",
                "run-1",
                "--contract",
                str(contract_path),
                "--workload",
                str(workload_path),
                "--step-timing",
                str(timing_path),
                "--output",
                str(output),
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(self.recorder.main(), 0)
            record = json.loads(output.read_text(encoding="ascii"))
            self.assertTrue(record["lease_clean"])
            self.assertTrue(record["exact_completion"])
            self.assertEqual(record["request_count"], 1)
            self.assertEqual(record["physical_devices"], [0, 1])

    def test_materializer_does_not_convert_completion_waves_to_zero_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract_path = root / "contract.json"
            contract_path.write_text(json.dumps(self._contract()), encoding="ascii")
            argv = [
                "materialize_standalone_traffic.py",
                "--contract",
                str(contract_path),
                "--case",
                "mixed",
                "--requests-output",
                str(root / "requests.json"),
                "--offsets-output",
                str(root / "offsets.json"),
                "--prompt-token-id",
                "11",
                "--model",
                "example-model",
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(self.materializer.main(), 2)
            self.assertFalse((root / "requests.json").exists())
            self.assertFalse((root / "offsets.json").exists())

    def test_builder_accepts_three_independent_complete_feature_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = self._contract()
            contract_path = root / "contract.json"
            contract_path.write_text(json.dumps(contract), encoding="ascii")
            feature = {"phase": "prefill", "actual_rows": 40, "effective_batch": 2}
            records = [self._write_run(root, contract, index, feature) for index in range(1, 4)]
            output = root / "evidence.json"
            argv = [
                "build_traffic_evidence.py",
                "--contract",
                str(contract_path),
                *sum((["--native-run", str(record)] for record in records), []),
                "--output",
                str(output),
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(self.builder.main(), 0)
            evidence = json.loads(output.read_text(encoding="ascii"))
            self.benchmark.validate_traffic_evidence(contract, evidence)
            self.assertEqual(evidence["scheduler_features"][0]["workload_count"], 3)

    def test_builder_rejects_feature_seen_in_only_two_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = self._contract()
            contract_path = root / "contract.json"
            contract_path.write_text(json.dumps(contract), encoding="ascii")
            records = [
                self._write_run(
                    root,
                    contract,
                    index,
                    {
                        "phase": "prefill",
                        "actual_rows": 40 if index < 3 else 41,
                        "effective_batch": 2,
                    },
                )
                for index in range(1, 4)
            ]
            argv = [
                "build_traffic_evidence.py",
                "--contract",
                str(contract_path),
                *sum((["--native-run", str(record)] for record in records), []),
                "--output",
                str(root / "evidence.json"),
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(self.builder.main(), 2)


if __name__ == "__main__":
    unittest.main()
