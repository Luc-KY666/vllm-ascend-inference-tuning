from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pypto_simulator.py"


def load_module():
    spec = importlib.util.spec_from_file_location("pypto_simulator_workflow_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SimulationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workflow = load_module()

    def fixtures(self, root: Path) -> dict[str, Path]:
        model = {"family": "example", "model_id": "example-1"}
        sleep = {
            "schema_version": 1,
            "backend": "a2a3",
            "execution_mode": "sleep",
            "coverage": {
                "strict_ready": True,
                "fail_closed_callable_ids": [],
                "unmodeled_execution": [],
            },
            "model": model,
        }
        timewarp = {
            **sleep,
            "execution_mode": "timewarp",
            "timewarp": {"sleep_oracle_required": True},
        }
        memory = {
            "schema_version": 1,
            "strict_ready": True,
            "support_domain": {"tp": 1, "lookup": "exact_only"},
        }
        acceptance = {
            "schema_version": 1,
            "status": "pass_fixture",
            "evidence_eligible": True,
            "formal_cann_9_acceptance": False,
        }
        adapter_source = """
def simulation_metadata():
    return {
        'schema_version': 1,
        'model': {'family': 'example', 'model_id': 'example-1'},
        'programs': {'decode': {'placement': 'all_ranks', 'ranks': [0]}},
        'support_domain': {'tp': 1, 'lookup': 'exact_only'},
        'metrics': {'endpoint': '/v1/completions', 'fields_ms': ['ttft_ms', 'tpot_ms', 'e2el_ms']},
    }

def validate_request_payload(payload):
    return None if payload.get('max_tokens') == 2 else 'max_tokens must be 2'

def extract_request_metrics(response, *, wall_duration_ms):
    return {
        'ttft_ms': response['ttft_ms'],
        'tpot_ms': response['tpot_ms'],
        'e2el_ms': response['e2el_ms'],
        'token_ids': response['token_ids'],
        'finish_reason': response['finish_reason'],
        'client_wall_ms': wall_duration_ms,
    }
"""
        values = {
            "sleep": sleep,
            "timewarp": timewarp,
            "memory": memory,
            "acceptance": acceptance,
        }
        paths: dict[str, Path] = {}
        for name, value in values.items():
            path = root / f"{name}.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            paths[name] = path
        adapter = root / "adapter.py"
        adapter.write_text(adapter_source, encoding="ascii")
        paths["adapter"] = adapter
        return paths

    def make_bundle(self, root: Path) -> Path:
        paths = self.fixtures(root)
        return self.workflow.build_bundle(
            output=root / "bundle",
            sleep_plan=paths["sleep"],
            timewarp_plan=paths["timewarp"],
            memory_profile=paths["memory"],
            adapter=paths["adapter"],
            acceptance=paths["acceptance"],
            serving_command=["python", "-m", "example.server"],
            serving_cwd=root,
            serving_env={"EXAMPLE": "1"},
            runtime={"python": sys.executable, "timeout_s": 30},
            allow_unaccepted=False,
        )

    def test_inspect_adapter_returns_automation_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = self.fixtures(Path(temporary))
            metadata = self.workflow.inspect_adapter(paths["adapter"])
        self.assertEqual(metadata["model"]["model_id"], "example-1")
        self.assertIn("metrics", metadata)

    def test_bundle_requires_strict_matching_plans_and_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = self.make_bundle(root)
            bundle = self.workflow.load_bundle(path)
        self.assertTrue(bundle["strict_ready"])
        self.assertEqual(bundle["model"]["model_id"], "example-1")
        self.assertTrue(bundle["acceptance"]["accepted"])

    def test_bundle_binds_exact_traffic_contract_and_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = self.fixtures(root)
            contract = {
                "schema_version": 1,
                "kind": "pypto_workload_contract",
                "manifest_sha256": "a" * 64,
                "workload_contract_sha256": "b" * 64,
            }
            evidence = {
                "schema_version": 1,
                "kind": "pypto_traffic_evidence",
                "status": "accepted",
                "evidence_eligible": True,
                "manifest_sha256": "a" * 64,
                "workload_contract_sha256": "b" * 64,
                "native_runs": [
                    {
                        "id": f"run-{index}",
                        "workload_sha256": f"{index:064x}",
                        "lease_clean": True,
                        "exact_completion": True,
                    }
                    for index in range(1, 4)
                ],
                "scheduler_features": [
                    {
                        "feature": {"phase": "prefill", "actual_rows": 16},
                        "source_run_ids": ["run-1", "run-2", "run-3"],
                    }
                ],
                "allow_extrapolation": False,
            }
            contract_path = root / "traffic-contract.json"
            evidence_path = root / "traffic-evidence.json"
            contract_path.write_text(json.dumps(contract), encoding="ascii")
            evidence_path.write_text(json.dumps(evidence), encoding="ascii")
            bundle_path = self.workflow.build_bundle(
                output=root / "bundle",
                sleep_plan=paths["sleep"],
                timewarp_plan=paths["timewarp"],
                memory_profile=paths["memory"],
                adapter=paths["adapter"],
                acceptance=paths["acceptance"],
                serving_command=["python", "-m", "example.server"],
                serving_cwd=root,
                serving_env={},
                runtime={},
                allow_unaccepted=False,
                traffic_contract=contract_path,
                traffic_evidence=evidence_path,
            )
            bundle = self.workflow.load_bundle(bundle_path)
            self.assertEqual(bundle["traffic"]["native_run_count"], 3)
            self.assertIn("traffic_contract", bundle["artifacts"])
            evidence["workload_contract_sha256"] = "c" * 64
            evidence_path.write_text(json.dumps(evidence), encoding="ascii")
            with self.assertRaisesRegex(self.workflow.WorkflowError, "drift"):
                self.workflow.load_bundle(bundle_path)

    def test_bundle_rejects_unpaired_traffic_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = self.fixtures(root)
            contract_path = root / "traffic-contract.json"
            contract_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "pypto_workload_contract",
                        "manifest_sha256": "a" * 64,
                        "workload_contract_sha256": "b" * 64,
                    }
                ),
                encoding="ascii",
            )
            with self.assertRaisesRegex(self.workflow.WorkflowError, "supplied together"):
                self.workflow.build_bundle(
                    output=root / "bundle",
                    sleep_plan=paths["sleep"],
                    timewarp_plan=paths["timewarp"],
                    memory_profile=paths["memory"],
                    adapter=paths["adapter"],
                    acceptance=paths["acceptance"],
                    serving_command=["python", "-m", "example.server"],
                    serving_cwd=root,
                    serving_env={},
                    runtime={},
                    allow_unaccepted=False,
                    traffic_contract=contract_path,
                )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = self.make_bundle(root)
            bundle = json.loads(path.read_text(encoding="utf-8"))
            sleep = Path(bundle["artifacts"]["sleep_plan"]["path"])
            sleep.write_text("{}", encoding="ascii")
            with self.assertRaisesRegex(self.workflow.WorkflowError, "drift"):
                self.workflow.load_bundle(path)

    def test_launch_dry_run_builds_sleep_and_timewarp_commands(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self.make_bundle(root)
            bundle_data = json.loads(bundle.read_text(encoding="utf-8"))
            bundle_data["runtime"]["sleep_graph_model_artifact"] = "timewarp_plan"
            bundle.write_text(json.dumps(bundle_data), encoding="utf-8")
            for mode in ("sleep", "timewarp"):
                output = root / f"run-{mode}"
                result = self.workflow.launch_bundle(
                    bundle_path=bundle,
                    mode=mode,
                    output=output,
                    command_override=[],
                    dry_run=True,
                    verify=True,
                )
                self.assertEqual(result, 0)
                record = json.loads((output / "launch.json").read_text(encoding="utf-8"))
                self.assertEqual(record["mode"], mode)
                self.assertIn("--memory-profile", record["command"])
                if mode == "sleep":
                    self.assertIn("--graph-model-plan", record["command"])
                    graph_index = record["command"].index("--graph-model-plan")
                    self.assertEqual(
                        record["command"][graph_index + 1],
                        bundle_data["artifacts"]["timewarp_plan"]["path"],
                    )
                self.assertEqual(record["command"][-3:], ["python", "-m", "example.server"])

    def test_prune_removes_only_derived_swimlane_with_complete_raw_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            complete = root / "complete"
            incomplete = root / "incomplete"
            complete.mkdir()
            incomplete.mkdir()
            for name in (
                "chip_swimlane_records.json",
                "deps.json",
                "dispatch_identity.json",
            ):
                (complete / name).write_text("{}", encoding="ascii")
            derived = complete / "merged_swimlane_1.json"
            derived.write_text("derived", encoding="ascii")
            skipped = incomplete / "merged_swimlane_2.json"
            skipped.write_text("keep", encoding="ascii")
            preview = self.workflow.prune_profiles(root, apply=False)
            self.assertEqual(preview["files"], 1)
            self.assertTrue(derived.is_file())
            applied = self.workflow.prune_profiles(root, apply=True)
            self.assertEqual(applied["files"], 1)
            self.assertFalse(derived.exists())
            self.assertTrue(skipped.is_file())
            self.assertEqual(len(applied["skipped"]), 1)

    def test_request_rejects_payload_outside_adapter_support_before_http(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self.make_bundle(root)
            with mock.patch.object(self.workflow.urllib.request, "urlopen") as urlopen:
                with self.assertRaisesRegex(self.workflow.WorkflowError, "support domain"):
                    self.workflow.request_bundle(
                        bundle_path=bundle,
                        base_url="http://127.0.0.1:8000",
                        payload={"prompt": "Hello", "max_tokens": 8},
                        output=None,
                        timeout=30.0,
                        verify=True,
                    )
            urlopen.assert_not_called()

    def test_request_uses_bundle_endpoint_and_adapter_metric_extractor(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(
                    {
                        "ttft_ms": 10.0,
                        "tpot_ms": 20.0,
                        "e2el_ms": 30.0,
                        "token_ids": [1, 2],
                        "finish_reason": "length",
                    }
                ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self.make_bundle(root)
            with mock.patch.object(
                self.workflow.urllib.request, "urlopen", return_value=Response()
            ) as urlopen:
                result = self.workflow.request_bundle(
                    bundle_path=bundle,
                    base_url="http://127.0.0.1:8000",
                    payload={"prompt": "Hello", "max_tokens": 2},
                    output=root / "request.json",
                    timeout=30.0,
                    verify=True,
                )
            self.assertEqual(result["metrics"]["e2el_ms"], 30.0)
            self.assertEqual(result["metrics"]["token_ids"], [1, 2])
            self.assertEqual(urlopen.call_args.args[0].full_url, "http://127.0.0.1:8000/v1/completions")
            self.assertTrue((root / "request.json").is_file())

    def test_workflow_rejects_missing_required_stages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "workflow.json"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "stages": [
                            {
                                "name": "inspect",
                                "command": ["true"],
                                "outputs": ["inspect.json"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(self.workflow.WorkflowError, "missing required stages"):
                self.workflow.run_workflow(
                    config, output=root / "result", resume=False, dry_run=True
                )

    def test_workflow_dry_run_covers_complete_stage_graph(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stages = []
            previous = None
            for name in self.workflow.REQUIRED_STAGES:
                stage = {
                    "name": name,
                    "command": ["true"],
                    "outputs": [f"{name}.json"],
                }
                if previous is not None:
                    stage["depends_on"] = [previous]
                stages.append(stage)
                previous = name
            config = root / "workflow.json"
            config.write_text(
                json.dumps({"schema_version": 2, "stages": stages}), encoding="utf-8"
            )
            result = self.workflow.run_workflow(
                config, output=root / "result", resume=False, dry_run=True
            )
        self.assertEqual(result.name, "simulation_bundle.json")


if __name__ == "__main__":
    unittest.main()
