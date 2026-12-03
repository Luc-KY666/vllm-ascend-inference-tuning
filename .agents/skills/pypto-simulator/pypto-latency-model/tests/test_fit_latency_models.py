from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NORMALIZE = ROOT / "pypto-profile" / "scripts" / "normalize_task_profile.py"
FIT = ROOT / "pypto-latency-model" / "scripts" / "fit_latency_models.py"
EXAMPLE = ROOT / "examples" / "generic-decode-task-profile.json"


class FitLatencyModelsTests(unittest.TestCase):
    def test_interpolation_axes_are_explicit_and_program_scoped(self) -> None:
        spec = importlib.util.spec_from_file_location("fit_latency_axes", FIT)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(
            module._interpolation_axes(
                ["model_fwd:effective_batch", "model_fwd:max_position"]
            ),
            {"model_fwd": ["effective_batch", "max_position"]},
        )
        with self.assertRaises(module.ContractError):
            module._interpolation_axes(["model_fwd:effective_batch", "model_fwd:effective_batch"])

    def test_latency_identity_is_caller_independent_but_separates_inputs_and_ranks(self) -> None:
        contract_path = ROOT / "pypto-common" / "pypto_contract.py"
        spec = importlib.util.spec_from_file_location("test_pypto_contract", contract_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        model = {"family": "example_distributed", "model_id": "example-tp2"}
        task = {
            "program": "target",
            "task_name": "tp_publish",
            "phase": "decode",
            "kind": "communication",
            "resource_shape": "AIV",
            "block_num": 32,
            "active_subslots": ["AIV0"],
            "kernel_names": ["tp_publish"],
            "kernel_ids": [-1, 7, -1],
            "metadata": {
                "latency_site_id": "42",
                "chip_rank": 0,
                "args": [
                    {
                        "idx": 0,
                        "type": "INPUT",
                        "dtype": "BFLOAT16",
                        "shape": [16, 128],
                        "strides": [128, 1],
                        "start_offset": "0",
                        "tensor_id": "allocation-a",
                    }
                ],
            },
        }
        original = contract.latency_group_key(task, model)
        task["phase"] = "prefill"
        task["kernel_ids"] = [-1, 99, -1]
        task["metadata"]["latency_site_id"] = "different-caller"
        task["metadata"]["args"][0]["tensor_id"] = "allocation-b"
        self.assertEqual(original, contract.latency_group_key(task, model))

        task["metadata"]["args"][0]["shape"] = [32, 128]
        different_input = contract.latency_group_key(task, model)
        self.assertNotEqual(original, different_input)

        task["metadata"]["args"][0]["shape"] = [16, 128]
        task["metadata"]["chip_rank"] = 1
        different_rank = contract.latency_group_key(task, model)
        self.assertNotEqual(original, different_rank)

    def test_shape_suite_uses_latency_projection_and_runtime_program(self) -> None:
        spec = importlib.util.spec_from_file_location("fit_latency_suite", FIT)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as temporary:
            suite_path = Path(temporary) / "suite.json"
            suite_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "points": [
                            {
                                "program": "target",
                                "features": {"slot_signature": [{"token_count": 8}]},
                                "latency_features": {
                                    "program": "target",
                                    "phase": "prefill",
                                    "effective_batch": 2,
                                    "position": 0,
                                },
                            }
                        ],
                    }
                )
            )
            suite = module._shape_suite(suite_path)

        self.assertEqual(
            suite,
            [
                {
                    "program": "target",
                    "features": {
                        "program": "target",
                        "phase": "prefill",
                        "effective_batch": 2,
                        "position": 0,
                    },
                    "feature_source": "latency_features",
                }
            ],
        )
        coverage = module._shape_coverage(
            [
                {
                    "latency_group_key": "model-fwd-rank0",
                    "signature": {"program": "model_fwd", "phase": "prefill"},
                    "points": [{"features": suite[0]["features"]}],
                },
                {
                    "latency_group_key": "decode-only-rank0",
                    "signature": {"program": "model_fwd", "phase": "decode"},
                    "points": [
                        {
                            "features": {
                                **suite[0]["features"],
                                "phase": "decode",
                                "position": 9,
                            }
                        }
                    ],
                },
            ],
            suite,
        )
        self.assertTrue(coverage["complete"])
        self.assertEqual(coverage["points"][0]["group_count"], 1)
        self.assertEqual(
            coverage["points"][0]["feature_source"], "latency_features"
        )

    def test_fits_block_rank_medians_independently(self) -> None:
        spec = importlib.util.spec_from_file_location("fit_latency_models", FIT)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        record = module._point_record(
            [8.0, 9.0, 10.0],
            {"AIC": [8.0, 9.0, 10.0]},
            {"AIC": [[2.0, 8.0], [3.0, 9.0], [4.0, 10.0]]},
        )

        self.assertEqual(
            record["subslot_models"]["AIC"][
                "block_rank_median_durations_us"
            ],
            [3.0, 9.0],
        )
        self.assertEqual(record["mean_duration_us"], 9.0)
        self.assertEqual(record["subslot_models"]["AIC"]["p95_duration_us"], 9.9)
        self.assertEqual(
            record["subslot_models"]["AIC"]["block_distribution_sample_count"],
            3,
        )
        self.assertEqual(
            record["subslot_models"]["AIC"]["block_rank_mean_durations_us"],
            [3.0, 9.0],
        )

    def test_builds_exact_median_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "profile"
            model = root / "model"
            subprocess.run(
                [
                    "python3",
                    str(NORMALIZE),
                    "--input",
                    str(EXAMPLE),
                    "--output",
                    str(profile),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    "python3",
                    str(FIT),
                    "--manifest",
                    str(profile / "profile_manifest.json"),
                    "--min-workloads",
                    "1",
                    "--output",
                    str(model),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            manifest = json.loads((model / "model_manifest.json").read_text())
            lookup = json.loads((model / "latency_lookup.json").read_text())
            lookup_csv = (model / "latency_lookup.csv").read_text().splitlines()

        self.assertEqual(manifest["status"], "baseline")
        self.assertEqual(manifest["minimum_independent_workloads_per_point"], 1)
        self.assertEqual(manifest["group_count"], 3)
        self.assertEqual(len(lookup["durations_us"]), 3)
        self.assertEqual(len(lookup["subslot_durations_us"]), 3)
        self.assertEqual(len(lookup_csv), 4)
        self.assertIn("features_json", lookup_csv[0])
        self.assertIn("duration_us", lookup_csv[0])
        medians = sorted(
            group["median_duration_us"] for group in manifest["groups"]
        )
        self.assertEqual(medians, [3.0, 7.0, 41.0])
        mix_group = next(
            group
            for group in manifest["groups"]
            if group["signature"]["resource_shape"] == "MIX"
        )
        self.assertEqual(
            {
                slot: model["median_duration_us"]
                for slot, model in mix_group["subslot_models"].items()
            },
            {"AIC": 41.0, "AIV0": 36.0, "AIV1": 35.0},
        )


if __name__ == "__main__":
    unittest.main()
