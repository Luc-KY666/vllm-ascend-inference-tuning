from __future__ import annotations

import importlib.util
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NORMALIZE = ROOT / "pypto-profile" / "scripts" / "normalize_task_profile.py"
FIT = ROOT / "pypto-latency-model" / "scripts" / "fit_latency_models.py"
PLAN = ROOT / "pypto-emulate" / "scripts" / "build_simulation_plan.py"
CONTROL = ROOT / "examples" / "generic_control.py"
EXAMPLE = ROOT / "examples" / "generic-decode-task-profile.json"


class SimulationPlanTests(unittest.TestCase):
    def test_multi_rank_callable_candidates_require_rank_aware_runtime(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_rank", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(
            module._candidate_chip_ranks(
                [
                    {"chip_rank": 0, "duration_us": 10.0},
                    {"chip_rank": 1, "duration_us": 11.0},
                ]
            ),
            {0, 1},
        )
        self.assertEqual(
            module._candidate_chip_ranks([{"chip_rank": 0}, {"chip_rank": 0}]),
            {0},
        )

    def test_kernel_shape_rank_variants_only_partition_control_outputs(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_rank_controls", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def candidate(rank: int, duration: float) -> dict:
            return {
                "capture_role": "request_prefill",
                "chip_rank": rank,
                "control_outputs": [{"chip_rank": rank, "token_id": 17 + rank}],
                "duration_us": duration,
                "features": {"phase": "prefill", "tp_world_size": 2},
                "subslot": "AIV0",
                "task_id": "5",
                "task_name": "greedy_local_merge",
            }

        candidates = [candidate(0, 11.0), candidate(1, 11.0)]
        model = module._build_rank_partitioned_kernel_model(
            "packed_greedy_fwd",
            1,
            candidates,
            candidates,
            {0, 1},
            used_preference=False,
            kernel_shape_mode=True,
        )

        self.assertEqual([item["chip_rank"] for item in model["rank_variants"]], [0, 1])
        self.assertEqual(
            [item["duration_us"] for item in model["rank_variants"]], [11.0, 11.0]
        )
        self.assertNotEqual(
            model["rank_variants"][0]["control_outputs"],
            model["rank_variants"][1]["control_outputs"],
        )
        with self.assertRaisesRegex(
            module.ContractError, "must share one scalar duration model"
        ):
            mismatched = [candidate(0, 11.0), candidate(1, 12.0)]
            module._build_rank_partitioned_kernel_model(
                "packed_greedy_fwd",
                1,
                mismatched,
                mismatched,
                {0, 1},
                used_preference=False,
                kernel_shape_mode=True,
            )

    def test_kernel_feature_variant_contains_scalar_duration_only(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_block_ranks", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        candidates = [
            {
                "duration_us": duration,
                "subslot": "AIV0",
                "features": {"phase": "decode"},
                "control_outputs": [],
            }
            for duration in (4.0, 5.0, 6.0)
        ]

        variant = module._feature_variant(candidates)

        self.assertEqual(variant["duration_us"], 5.0)
        self.assertNotIn("block_duration_mapping", variant)
        self.assertNotIn("block_duration_us_by_subslot", variant)

    def test_kernel_feature_variant_binds_one_exact_shape_key(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_shape_variant", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        candidates = [
            {
                "duration_us": 5.0,
                "features": {"phase": "prefill", "max_position": 4_128},
                "kernel_shape_key": "shape-a",
                "control_outputs": [],
            },
            {
                "duration_us": 7.0,
                "features": {"phase": "prefill", "max_position": 4_128},
                "kernel_shape_key": "shape-a",
                "control_outputs": [],
            },
        ]
        variant = module._feature_variant(candidates)
        self.assertEqual(variant["kernel_shape_key"], "shape-a")
        with self.assertRaisesRegex(module.ContractError, "one kernel shape key"):
            module._feature_variant(
                [candidates[0], {**candidates[1], "kernel_shape_key": "shape-b"}]
            )

        spec = importlib.util.spec_from_file_location("simulation_plan", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        candidates = [
            {"capture_role": "initialization_warmup_prefill", "duration_us": 100.0},
            {"capture_role": "request_prefill", "duration_us": 20.0},
        ]

        selected, used_preference = module._select_kernel_candidates(
            candidates, {"request_prefill"}
        )
        fallback, used_fallback_preference = module._select_kernel_candidates(
            candidates[:1], {"request_prefill"}
        )

        self.assertTrue(used_preference)
        self.assertEqual(selected, candidates[1:])
        self.assertFalse(used_fallback_preference)
        self.assertEqual(fallback, candidates[:1])

    def test_prediction_requires_complete_multilinear_cell(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_interpolation", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def point(batch: int, tokens: int, duration: float) -> dict:
            return {
                "features": {"batch": batch, "phase": "prefill", "tokens": tokens},
                "latency_key": f"b{batch}-t{tokens}",
                "confidence": "measured",
                "median_duration_us": duration,
                "subslot_models": {
                    "AIV0": {
                        "median_duration_us": duration / 2,
                    }
                },
            }

        points = [
            point(1, 8, 18.0),
            point(1, 16, 26.0),
            point(4, 8, 48.0),
            point(4, 16, 56.0),
        ]
        prediction, kind = module._predict(
            {"points": points, "interpolation_axes": ["batch", "tokens"]},
            {"batch": 2, "phase": "prefill", "tokens": 12},
            "median",
        )

        self.assertEqual(kind, "interpolated_complete_cell")
        self.assertIsNotNone(prediction)
        self.assertAlmostEqual(prediction["duration_us"], 32.0)

        prediction, kind = module._predict(
            {"points": points[:-1], "interpolation_axes": ["batch", "tokens"]},
            {"batch": 2, "phase": "prefill", "tokens": 12},
            "median",
        )
        self.assertIsNone(prediction)
        self.assertEqual(kind, "incomplete_interpolation_cell")

        duplicate = dict(points[0])
        duplicate["latency_key"] = "duplicate"
        prediction, kind = module._predict(
            {"points": [points[0], duplicate], "interpolation_axes": ["batch", "tokens"]},
            {"batch": 1, "phase": "prefill", "tokens": 8},
            "median",
        )
        self.assertIsNone(prediction)
        self.assertEqual(kind, "duplicate_exact_feature_point")

    def test_prediction_reuses_exact_operator_input_without_caller_axis_profile(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_operator_reuse", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        point = {
            "features": {"phase": "prefill", "tokens_per_slot": 8},
            "latency_key": "measured-q8",
            "confidence": "measured",
            "median_duration_us": 12.0,
            "subslot_models": {
                "AIV0": {
                    "median_duration_us": 6.0,
                }
            },
        }
        group = {
            "signature": {
                "kernel_names": ["gdn_c16_chunk_scan"],
                "argument_signature": [
                    {
                        "idx": 0,
                        "type": "INPUT",
                        "dtype": "BFLOAT16",
                        "shape": [16, 128],
                        "strides": [128, 1],
                        "start_offset": "0",
                    }
                ],
            },
            "points": [point],
            "interpolation_axes": ["tokens_per_slot"],
        }
        prediction, kind = module._predict(
            group,
            {"phase": "prefill", "tokens_per_slot": 5},
            "median",
        )
        self.assertEqual(kind, "exact_operator_input_reuse")
        self.assertEqual(prediction["duration_us"], 12.0)

        prediction, kind = module._predict(
            group,
            {"phase": "decode", "tokens_per_slot": 5},
            "median",
        )
        self.assertIsNone(prediction)
        self.assertEqual(kind, "categorical_feature_miss")

        group["signature"]["argument_signature"] = []
        prediction, kind = module._predict(
            group,
            {"phase": "prefill", "tokens_per_slot": 5},
            "median",
        )
        self.assertIsNone(prediction)
        self.assertEqual(kind, "extrapolation_rejected")

    def test_kernel_shape_prediction_is_independent_of_caller_and_rank(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_kernel_shape", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        task = {
            "task_id": "caller-a",
            "program": "model_fwd",
            "block_num": 2,
            "kernel_ids": [-1, 7, -1],
            "kernel_names_by_subslot": {"AIV0": "rms_norm"},
            "metadata": {
                "chip_rank": 1,
                "latency_site_id": "site-a",
                "args": [
                    {"idx": 0, "type": "INPUT", "shape": [16, 5120], "tensor_id": "allocation-a"},
                    {"idx": 1, "type": "INPUT", "shape": [5120]},
                ],
            },
        }
        key = module.kernel_shape_key("rms_norm", task)
        groups = {
            key: {
                "kernel_shape_key": key,
                "confidence": "measured",
                "median_duration_us": 9.0,
                "rms_duration_us": 11.0,
                "p90_duration_us": 13.0,
            }
        }
        prediction, kind, keys = module._kernel_task_prediction(
            task, groups, "rms", {"rms_norm": "p90"}
        )
        self.assertEqual(kind, "exact_kernel_shape")
        self.assertEqual(keys, [key])
        self.assertEqual(prediction["subslots"], {"AIV0": 13.0})

        task["task_id"] = "caller-b"
        task["program"] = "another_program"
        task["metadata"]["chip_rank"] = 0
        task["metadata"]["latency_site_id"] = "site-b"
        task["metadata"]["args"][0]["tensor_id"] = "allocation-b"
        prediction, kind, keys = module._kernel_task_prediction(
            task, groups, "median"
        )
        self.assertEqual(kind, "exact_kernel_shape")
        self.assertEqual(keys, [key])
        self.assertIsNotNone(prediction)

        task["metadata"]["args"][0]["shape"] = [32, 5120]
        prediction, kind, _ = module._kernel_task_prediction(task, groups, "median")
        self.assertIsNone(prediction)
        self.assertEqual(kind, "missing_kernel_shape")

    def test_kernel_shape_prediction_selects_exact_value_dependent_context(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_conditioned", PLAN)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        task = {
            "task_id": "attention",
            "program": "model_fwd",
            "features": {"position": 14_368},
            "kernel_ids": [-1, 7, -1],
            "kernel_names_by_subslot": {"AIV0": "paged_attention"},
            "metadata": {
                "args": [
                    {"idx": 0, "type": "INPUT", "shape": [4]},
                    {"idx": 1, "type": "INPUT", "shape": [32, 157]},
                ]
            },
        }
        signature = module.kernel_shape_signature("paged_attention", task)
        key = module.kernel_shape_key("paged_attention", task)
        group = {
            "kernel_shape_key": key,
            "signature": signature,
            "confidence": "measured",
            "duration_conditioning": {
                "method": "exact_adapter_latency_context_v1",
                "selection": "exact_only",
                "points": [
                    {
                        "latency_context": {"position": 32},
                        "confidence": "measured",
                        "median_duration_us": 1_100.0,
                    },
                    {
                        "latency_context": {"position": 14_368},
                        "confidence": "measured",
                        "median_duration_us": 13_000.0,
                    },
                ],
            },
        }

        class Adapter:
            @staticmethod
            def kernel_latency_context(kernel_name, features):
                return {"position": features["position"]} if kernel_name == "paged_attention" else None

        model = {"groups": [group]}
        prediction, kind, _ = module._kernel_task_prediction(
            task, {key: group}, "median", model_manifest=model, adapter=Adapter()
        )
        self.assertEqual(kind, "exact_kernel_shape_and_latency_context")
        self.assertEqual(prediction["duration_us"], 13_000.0)

        task["features"]["position"] = 8_224
        prediction, kind, _ = module._kernel_task_prediction(
            task, {key: group}, "median", model_manifest=model, adapter=Adapter()
        )
        self.assertIsNone(prediction)
        self.assertIn("missing exact kernel latency context", kind)

    def test_kernel_estimator_overrides_require_exact_unique_names(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_kernel_override", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(
            module._parse_kernel_estimator_overrides(["gdn_chunk=p90"]),
            {"gdn_chunk": "p90"},
        )
        with self.assertRaises(module.ContractError):
            module._parse_kernel_estimator_overrides(["gdn_chunk=p90", "gdn_chunk=mean"])
        with self.assertRaises(module.ContractError):
            module._parse_kernel_estimator_overrides(["gdn_chunk=unknown"])

    def test_feature_estimator_override_requires_exact_coordinate(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_estimator", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        overrides = module._parse_feature_estimator_overrides(
            ["prefill_fwd:active_batch=4=trimmed_mean"]
        )
        self.assertEqual(
            module._select_estimator(
                "prefill_fwd",
                {"active_batch": 4, "active_tokens": 32},
                overrides,
                {},
                "median",
            ),
            "trimmed_mean",
        )
        self.assertEqual(
            module._select_estimator(
                "prefill_fwd",
                {"active_batch": 1, "active_tokens": 3},
                overrides,
                {},
                "median",
            ),
            "median",
        )
        with self.assertRaises(module.ContractError):
            module._parse_feature_estimator_overrides(
                ["prefill_fwd:active_batch=4=unknown"]
            )

        spec = importlib.util.spec_from_file_location("simulation_plan", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(
            module._unmodeled_compiled_callable_ids(
                {"prefill_fwd": {0: {}, 1: {}}, "topk_select_fwd": {0: {}}},
                [{"program": "prefill_fwd", "func_id": 0}],
            ),
            ["prefill_fwd:1", "topk_select_fwd:0"],
        )

    def test_child_reference_parser_is_explicit(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_refs", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(
            module._parse_child_refs(
                ["prefill_fwd:0", "prefill_fwd:7"], "--declare-inactive-child"
            ),
            {("prefill_fwd", 0), ("prefill_fwd", 7)},
        )
        with self.assertRaises(module.ContractError):
            module._parse_child_refs(["prefill_fwd"], "--declare-inactive-child")

    def test_reachability_report_must_be_complete_static_proof(self) -> None:
        spec = importlib.util.spec_from_file_location("simulation_plan_proof", PLAN)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "reachability.json"
            source_plan = Path(temporary) / "candidate-plan.json"
            orchestration = Path(temporary) / "model.cpp"
            source_plan.write_text("{}", encoding="ascii")
            orchestration.write_text("void entry() {}\n", encoding="ascii")
            report = {
                "schema_version": 1,
                "evidence_kind": "generated_orchestration_static_predicate_proof",
                "capture_absence_used_as_proof": False,
                "strict_ready": True,
                "target_callable_ids": ["model_fwd:3", "model_fwd:4"],
                "proven_inactive_callable_ids": ["model_fwd:3", "model_fwd:4"],
                "unresolved_callable_ids": [],
                "reachable_callable_ids": [],
                "orchestration_source": {
                    "path": str(orchestration),
                    "sha256": hashlib.sha256(orchestration.read_bytes()).hexdigest(),
                },
                "source_plan": {
                    "path": str(source_plan),
                    "sha256": hashlib.sha256(source_plan.read_bytes()).hexdigest(),
                },
                "contract": {"row_extent": 16},
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")

            children, identity = module._load_inactive_reachability_report(report_path)
            self.assertEqual(children, {("model_fwd", 3), ("model_fwd", 4)})
            self.assertIsNotNone(identity)
            self.assertEqual(identity["contract"], {"row_extent": 16})

            report["proven_inactive_callable_ids"] = ["model_fwd:3"]
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(module.ContractError):
                module._load_inactive_reachability_report(report_path)

    def test_generic_plan_has_constant_token_id_and_strict_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "profile"
            model = root / "model"
            plan = root / "plan"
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
            rejected = subprocess.run(
                [
                    "python3",
                    str(PLAN),
                    "--profile-manifest",
                    str(profile / "profile_manifest.json"),
                    "--model-manifest",
                    str(model / "model_manifest.json"),
                    "--strict",
                    "--output",
                    str(root / "rejected-strict-plan"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("scalar kernel-name/ordered-input-shapes", rejected.stderr)
            subprocess.run(
                [
                    "python3",
                    str(PLAN),
                    "--profile-manifest",
                    str(profile / "profile_manifest.json"),
                    "--model-manifest",
                    str(model / "model_manifest.json"),
                    "--sampled-token-id",
                    "7",
                    "--allow-legacy-task-feature-model",
                    "--output",
                    str(plan),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            generated = json.loads((plan / "simulation_plan.json").read_text())
            native_plan = root / "native-plan"
            subprocess.run(
                [
                    "python3",
                    str(PLAN),
                    "--profile-manifest",
                    str(profile / "profile_manifest.json"),
                    "--model-manifest",
                    str(model / "model_manifest.json"),
                    "--sampled-token-id",
                    "7",
                    "--backend",
                    "a2a3",
                    "--allow-legacy-task-feature-model",
                    "--output",
                    str(native_plan),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            native_generated = json.loads(
                (native_plan / "simulation_plan.json").read_text()
            )

        self.assertFalse(generated["coverage"]["strict_ready"])
        self.assertEqual(
            generated["coverage"]["performance_model"], "legacy_task_feature"
        )
        self.assertEqual(generated["backend"], "a2a3")
        self.assertEqual(native_generated["backend"], "a2a3")
        self.assertEqual(
            generated["interception_layer"],
            "a2a3_device_child_dispatch",
        )
        self.assertEqual(native_generated["coverage"], generated["coverage"])
        self.assertEqual(generated["coverage"]["runtime_callable_count"], 5)
        self.assertEqual(generated["coverage"]["runtime_callable_conflicts"], [])
        self.assertFalse(generated["coverage"]["npu_accessed"])
        self.assertEqual(generated["coverage"]["simulated_task_count"], 3)
        greedy = next(
            task for task in generated["tasks"] if task["task_id"] == "t2"
        )
        attention = next(
            task for task in generated["tasks"] if task["task_id"] == "t1"
        )
        self.assertEqual(greedy["control_outputs"][0]["token_id"], 7)
        self.assertEqual(
            attention["predicted_subslot_durations_us"],
            {"AIC": 41.0, "AIV0": 36.0, "AIV1": 35.0},
        )

    def test_materializes_only_first_sampled_id_column(self) -> None:
        spec = importlib.util.spec_from_file_location("generic_control", CONTROL)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(
            module.materialize_token_ids(batch_size=2, width=4, token_id=9),
            [[9, 0, 0, 0], [9, 0, 0, 0]],
        )


if __name__ == "__main__":
    unittest.main()
