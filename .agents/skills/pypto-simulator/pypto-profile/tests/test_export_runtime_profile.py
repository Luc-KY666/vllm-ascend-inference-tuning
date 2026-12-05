from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "pypto-profile" / "scripts" / "export_runtime_profile.py"


class ExportRuntimeProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("export_runtime_profile", SCRIPT)
        assert spec and spec.loader
        cls.exporter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.exporter)

    def test_tensormap_topology_distinguishes_vector_lanes(self) -> None:
        metadata = {
            "metadata": {
                "runtime": "tensormap_and_ringbuffer",
                "core_types": ["aic"] * 20 + ["aiv"] * 40,
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            capture = Path(temporary) / "chip_swimlane_records.json"
            capture.write_text(json.dumps(metadata), encoding="utf-8")
            slots = self.exporter._physical_slot_map(
                capture, {"runtime": "tensormap_and_ringbuffer"}
            )

        self.assertEqual(slots[0], "AIC")
        self.assertEqual(slots[20], "AIV0")
        self.assertEqual(slots[21], "AIV1")
        self.assertEqual(slots[58], "AIV0")
        self.assertEqual(slots[59], "AIV1")
        active = ["AIC", "AIV0", "AIV1"]
        self.assertEqual(
            self.exporter._slot({"core_type": "aiv", "core_id": 20}, active, slots),
            "AIV0",
        )
        self.assertEqual(
            self.exporter._slot({"core_type": "aiv", "core_id": 21}, active, slots),
            "AIV1",
        )

    def test_uses_timing_dispatch_as_independent_workload_identity(self) -> None:
        identity = {
            "owner_instance_id": "owner-a",
            "run_id": 7,
            "endpoint_dispatch_id": 9,
            "callable_digest": "0123456789abcdef" * 4,
        }
        with tempfile.TemporaryDirectory() as temporary:
            capture = Path(temporary)
            (capture / "dispatch_identity.timing.json").write_text(
                json.dumps(identity), encoding="utf-8"
            )
            workload_id, metadata = self.exporter._workload_identity(capture, None)

        self.assertEqual(workload_id, "owner-a:7:9:0123456789abcdef")
        self.assertEqual(metadata["run_id"], 7)

    def test_inline_feature_json_is_not_treated_as_a_path(self) -> None:
        value = {"axis": list(range(128)), "kind": "homogeneous"}
        raw = json.dumps(value)
        self.assertEqual(self.exporter._json_object(raw, "--features-json"), value)

    def test_capture_rank_requires_identity_and_path_to_agree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            capture = Path(temporary) / "rank1" / "d0"
            capture.mkdir(parents=True)
            (capture / "dispatch_identity.timing.json").write_text(
                json.dumps({"chip_rank": 1}), encoding="utf-8"
            )
            self.assertEqual(self.exporter._capture_rank(capture), 1)
            (capture / "dispatch_identity.timing.json").write_text(
                json.dumps({"chip_rank": 0}), encoding="utf-8"
            )
            with self.assertRaisesRegex(self.exporter.ContractError, "rank identity mismatch"):
                self.exporter._capture_rank(capture)

    def test_single_vector_slot_does_not_depend_on_physical_lane(self) -> None:
        row = {"core_type": "aiv", "core_id": 59}
        self.assertEqual(self.exporter._slot(row, ["AIV0"], {}), "AIV0")

    def test_rejects_unvalidated_tensormap_topology(self) -> None:
        metadata = {"metadata": {"core_types": ["aic", "aiv", "aiv", "aic"]}}
        with tempfile.TemporaryDirectory() as temporary:
            capture = Path(temporary) / "chip_swimlane_records.json"
            capture.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(self.exporter.ContractError, "topology"):
                self.exporter._physical_slot_map(
                    capture, {"runtime": "tensormap_and_ringbuffer"}
                )
    def test_distributed_runtime_task_names_are_communication(self) -> None:
        for name in ("tp_publish", "tp_wait", "tp_reduce", "remote_store", "notify_peer"):
            self.assertIsNotNone(self.exporter.COMM_RE.search(name), name)
        self.assertIsNone(self.exporter.COMM_RE.search("rms_norm"))

    def test_unwraps_standalone_dispatch_features(self) -> None:
        identity = {
            "schema_version": 1,
            "dispatch_ordinal": 2,
            "program": "target",
            "features": {"phase": "decode", "actual_rows": 4, "chip_rank": 1},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "dispatch_identity.json"
            path.write_text(json.dumps(identity), encoding="utf-8")
            self.assertEqual(self.exporter._features(str(path)), identity["features"])

    def test_model_adapter_can_describe_non_int32_control_output(self) -> None:
        class Adapter:
            @staticmethod
            def profile_control_outputs(task, task_name):
                if task_name != "packed":
                    return []
                return [{"name": "decision", "dtype": "float32", "role": "control"}]

        outputs = self.exporter._control_outputs({}, "packed", Adapter())
        self.assertEqual(outputs, [{"name": "decision", "dtype": "float32", "role": "control"}])

    def test_adapter_can_condition_selected_kernel_without_renaming_it(self) -> None:
        class Adapter:
            @staticmethod
            def kernel_latency_context(kernel_name, features):
                if kernel_name != "paged_attention":
                    return None
                return {"position": features["position"]}

        self.assertEqual(
            self.exporter._kernel_latency_context(
                Adapter(), "paged_attention", {"position": 14_368}
            ),
            {"position": 14_368},
        )
        self.assertIsNone(
            self.exporter._kernel_latency_context(
                Adapter(), "linear", {"position": 14_368}
            )
        )

    def test_kernel_signature_contains_only_name_and_ordered_input_shapes(self) -> None:
        task = {
            "metadata": {
                "args": [
                    {"idx": 2, "type": "OUTPUT_EXISTING", "shape": [16, 99]},
                    {"idx": 1, "type": "INPUT", "shape": [99, 64]},
                    {"idx": 0, "type": "INOUT", "shape": [16, 64]},
                ]
            }
        }

        self.assertEqual(
            self.exporter.kernel_shape_signature("linear", task),
            {
                "kernel_name": "linear",
                "ordered_input_shapes": [[16, 64], [99, 64]],
            },
        )

    def test_model_adapter_control_output_must_be_structured(self) -> None:
        class Adapter:
            @staticmethod
            def profile_control_outputs(task, task_name):
                return "invalid"

        with self.assertRaisesRegex(self.exporter.ContractError, "list of objects"):
            self.exporter._control_outputs({}, "packed", Adapter())


if __name__ == "__main__":
    unittest.main()
