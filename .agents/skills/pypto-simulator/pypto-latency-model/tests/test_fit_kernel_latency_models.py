from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIT = ROOT / "pypto-latency-model" / "scripts" / "fit_kernel_latency_models.py"


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sample(
    shape: list[int],
    duration: float,
    workload: str,
    block_num: int = 2,
    latency_context: dict | None = None,
    kernel_name: str = "rms_norm",
) -> dict:
    signature = {
        "kernel_name": kernel_name,
        "ordered_input_shapes": [shape, [5120]],
    }
    key = hashlib.sha256(canonical(signature).encode("utf-8")).hexdigest()[:24]
    return {
        "kernel_shape_key": key,
        "signature": signature,
        **({"latency_context": latency_context} if latency_context is not None else {}),
        "duration_samples_us": [duration],
        "observed_func_ids": [7],
        "observed_subslots": ["AIV0"],
        "observed_block_nums": [block_num],
        "invocation_count": 64,
        "example_task_ids": ["caller-site-does-not-enter-key"],
        "workload_id": workload,
    }


class FitKernelLatencyModelsTests(unittest.TestCase):
    def test_explicit_kernel_exclusion_is_audited(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = []
            for index in range(3):
                workload = f"workload-{index}"
                path = root / f"profile-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "kind": "pypto_kernel_profile",
                            "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
                            "source": {"workload_id": workload},
                            "kernel_samples": [
                                sample([16, 5120], 10.0, workload),
                                sample(
                                    [2, 1], 100.0 + index, workload, kernel_name="tp_wait"
                                ),
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                manifests.append(path)
            output = root / "model"
            command = ["python3", str(FIT)]
            for path in manifests:
                command.extend(("--manifest", str(path)))
            command.extend(
                ("--exclude-kernel-name", "tp_wait", "--output", str(output))
            )
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            model = json.loads((output / "kernel_model_manifest.json").read_text())
            coverage = json.loads((output / "coverage.json").read_text())

        self.assertEqual(model["excluded_kernel_names"], ["tp_wait"])
        self.assertEqual(model["excluded_sample_counts"], {"tp_wait": 3})
        self.assertEqual(coverage["excluded_kernel_names"], ["tp_wait"])
        self.assertEqual(
            {group["signature"]["kernel_name"] for group in model["groups"]},
            {"rms_norm"},
        )

    def test_aggregates_callers_by_kernel_and_ordered_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = []
            for index, duration in enumerate((8.0, 10.0, 12.0), start=1):
                path = root / f"profile-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "kind": "pypto_kernel_profile",
                            "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
                            "source": {
                                "workload_id": f"workload-{index}",
                                "program": f"caller-{index}",
                                "chip_rank": index % 2,
                            },
                            "kernel_samples": [
                                sample([16, 5120], duration, f"workload-{index}"),
                                sample([32, 5120], duration + 20, f"workload-{index}"),
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                manifests.append(path)
            output = root / "model"
            command = ["python3", str(FIT)]
            for path in manifests:
                command.extend(("--manifest", str(path)))
            command.extend(("--output", str(output)))
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            model = json.loads((output / "kernel_model_manifest.json").read_text())

        self.assertEqual(model["kind"], "pypto_kernel_latency_model")
        self.assertEqual(model["required_latency_context_kernels"], [])
        self.assertEqual(model["latency_context_contract"]["selection"], "exact_only")
        self.assertEqual({group["workload_count"] for group in model["groups"]}, {3})
        durations = {
            tuple(group["signature"]["ordered_input_shapes"][0]): group["median_duration_us"]
            for group in model["groups"]
        }
        rms_durations = {
            tuple(group["signature"]["ordered_input_shapes"][0]): group["rms_duration_us"]
            for group in model["groups"]
        }
        self.assertEqual(durations[(16, 5120)], 10.0)
        self.assertEqual(durations[(32, 5120)], 30.0)
        self.assertAlmostEqual(rms_durations[(16, 5120)], (8**2 + 10**2 + 12**2) ** 0.5 / 3**0.5)
        self.assertAlmostEqual(rms_durations[(32, 5120)], (28**2 + 30**2 + 32**2) ** 0.5 / 3**0.5)

    def test_value_dependent_kernel_keeps_one_shape_group_with_exact_context_points(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = []
            contexts = (
                {"phase": "prefill", "slot_token_positions": [[2048, 32], [2048, 32]]},
                {
                    "phase": "prefill",
                    "slot_token_positions": [[2048, 14368], [2048, 14368]],
                },
            )
            for index in range(3):
                path = root / f"profile-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "kind": "pypto_kernel_profile",
                            "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
                            "source": {"workload_id": f"workload-{index}"},
                            "kernel_samples": [
                                sample(
                                    [4096, 3072],
                                    1_100.0 + index,
                                    f"workload-{index}",
                                    latency_context=contexts[0],
                                ),
                                sample(
                                    [4096, 3072],
                                    13_000.0 + index,
                                    f"workload-{index}",
                                    latency_context=contexts[1],
                                ),
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                manifests.append(path)
            output = root / "model"
            command = ["python3", str(FIT)]
            for path in manifests:
                command.extend(("--manifest", str(path)))
            command.extend(("--output", str(output)))
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            model = json.loads((output / "kernel_model_manifest.json").read_text())

        self.assertEqual(model["kernel_shape_count"], 1)
        self.assertEqual(
            model["required_latency_context_kernels"], ["rms_norm"]
        )
        self.assertEqual(model["latency_context_contract"]["required_kernels"], ["rms_norm"])
        group = model["groups"][0]
        self.assertNotIn("median_duration_us", group)
        points = group["duration_conditioning"]["points"]
        durations = {
            point["latency_context"]["slot_token_positions"][0][1]: point[
                "median_duration_us"
            ]
            for point in points
        }
        self.assertEqual(durations, {32: 1101.0, 14368: 13001.0})
        self.assertEqual({canonical(point["latency_context"]) for point in points}, {canonical(value) for value in contexts})

    def test_corrupt_invalidation_marker_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "INVALIDATED_KERNEL_CELLS.json"
            marker.write_text("{not-json", encoding="utf-8")
            manifest = root / "profile.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "pypto_kernel_profile",
                        "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
                        "source": {"workload_id": "workload-a"},
                        "kernel_samples": [sample([16, 5120], 8.0, "workload-a")],
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    "python3",
                    str(FIT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(root / "model"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("invalid invalidation marker", completed.stderr)

    def test_unrelated_valid_kernel_cell_marker_is_audited_but_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "INVALIDATED_KERNEL_CELLS.json"
            marker.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "invalidated_kernel_cell",
                        "status": "invalidated",
                        "exclude_from_fit": True,
                        "invalidated_kernel_shape_keys": ["legacy-key"],
                    }
                ),
                encoding="utf-8",
            )
            manifest = root / "profile.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "pypto_kernel_profile",
                        "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
                        "source": {"workload_id": "workload-a"},
                        "kernel_samples": [sample([16, 5120], 8.0, "workload-a")],
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    "python3",
                    str(FIT),
                    "--manifest",
                    str(manifest),
                    "--min-samples",
                    "1",
                    "--min-workloads",
                    "1",
                    "--output",
                    str(root / "model"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_block_configuration_is_audited_but_not_a_duration_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "profile.json"
            first = sample([16, 5120], 8.0, "workload-a", block_num=2)
            second = sample([16, 5120], 10.0, "workload-b", block_num=4)
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "pypto_kernel_profile",
                        "performance_contract": "duration_by_kernel_name_and_ordered_input_shapes",
                        "source": {"workload_id": "workload-a"},
                        "kernel_samples": [first, second],
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    "python3",
                    str(FIT),
                    "--manifest",
                    str(manifest),
                    "--min-samples",
                    "2",
                    "--min-workloads",
                    "2",
                    "--output",
                    str(root / "model"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            model = json.loads(
                (root / "model" / "kernel_model_manifest.json").read_text()
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(model["groups"]), 1)
        self.assertEqual(model["groups"][0]["median_duration_us"], 9.0)
        self.assertNotIn("block_num", model["groups"][0])
        self.assertNotIn("observed_block_nums", model["groups"][0])
        self.assertFalse(
            any(key.startswith("block_rank_") for key in model["groups"][0])
        )


if __name__ == "__main__":
    unittest.main()
