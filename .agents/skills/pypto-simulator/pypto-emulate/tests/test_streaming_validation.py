from __future__ import annotations

import asyncio
import importlib.util
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "pypto-emulate" / "scripts" / "run_streaming_benchmark.py"
VALIDATION = ROOT / "pypto-emulate" / "scripts" / "run_streaming_validation.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()


class StreamingBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workload = load_module("run_streaming_benchmark", WORKLOAD)
        cls.validation = load_module("run_streaming_validation", VALIDATION)

    def test_build_prompt_has_exact_token_count(self) -> None:
        prompt = self.workload.build_prompt(FakeTokenizer(), 17, 42)
        self.assertEqual(len(FakeTokenizer().encode(prompt)), 17)

    def test_random_request_shapes_are_reproducible_and_bounded(self) -> None:
        case = {
            "id": "random-shapes",
            "requests": 32,
            "input_tokens": {"distribution": "uniform", "min": 8, "max": 16},
            "output_tokens": {"distribution": "uniform", "min": 2, "max": 7},
        }
        first = self.workload.sample_request_shapes(case, 20261126)
        second = self.workload.sample_request_shapes(case, 20261126)
        self.assertEqual(first, second)
        self.assertTrue(all(8 <= input_len <= 16 for input_len, _ in first))
        self.assertTrue(all(2 <= output_len <= 7 for _, output_len in first))
        self.assertGreater(len(set(first)), 1)

    def test_fixed_request_shapes_remain_exact(self) -> None:
        case = {
            "id": "fixed-shapes",
            "requests": 3,
            "input_tokens": 11,
            "output_tokens": 5,
        }
        self.assertEqual(
            self.workload.sample_request_shapes(case, 42), [(11, 5), (11, 5), (11, 5)]
        )

    def test_explicit_request_shapes_expand_in_declared_order(self) -> None:
        case = {
            "id": "mixed",
            "requests": 5,
            "request_shapes": [
                {"input_tokens": 8, "output_tokens": 2, "repeat": 2},
                {"input_tokens": 32, "output_tokens": 7},
                {"input_tokens": 128, "output_tokens": 4, "repeat": 2},
            ],
        }
        self.assertEqual(
            self.workload.sample_request_shapes(case, 999),
            [(8, 2), (8, 2), (32, 7), (128, 4), (128, 4)],
        )

    def test_dynamic_batching_example_compiles_to_stable_exact_contract(self) -> None:
        path = ROOT / "examples" / "mixed-length-dynamic-batching.json"
        manifest = self.workload.load_manifest(path)
        first = self.workload.build_workload_contract(manifest, "a" * 64)
        second = self.workload.build_workload_contract(manifest, "a" * 64)
        self.assertEqual(first, second)
        self.assertFalse(first["simulation_eligible"])
        self.assertEqual(len(first["cases"]), 3)
        self.assertEqual(len(first["cases"][0]["request_shapes"]), 16)
        self.assertEqual(len(first["cases"][1]["request_shapes"]), 24)
        self.assertEqual(len(first["cases"][2]["request_shapes"]), 32)
        trace_round = first["cases"][1]["rounds"][0]
        self.assertEqual(len(trace_round["arrival_offsets_ms"]), 24)
        self.assertEqual(trace_round["arrival_offsets_ms"][-1], 30.0)

    def test_traffic_evidence_requires_three_clean_runs_per_feature(self) -> None:
        manifest = {
            "schema_version": 1,
            "seed": 1,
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
        contract = self.workload.build_workload_contract(manifest, "b" * 64)
        runs = [
            {
                "id": f"run-{index}",
                "workload_sha256": f"{index:064x}",
                "lease_clean": True,
                "exact_completion": True,
            }
            for index in range(1, 4)
        ]
        evidence = {
            "schema_version": 1,
            "kind": "pypto_traffic_evidence",
            "status": "accepted",
            "evidence_eligible": True,
            "workload_contract_sha256": contract["workload_contract_sha256"],
            "manifest_sha256": contract["manifest_sha256"],
            "native_runs": runs,
            "scheduler_features": [
                {
                    "feature": {"phase": "prefill", "actual_rows": 40},
                    "source_run_ids": ["run-1", "run-2", "run-3"],
                }
            ],
            "allow_extrapolation": False,
        }
        self.workload.validate_traffic_evidence(contract, evidence)
        evidence["scheduler_features"][0]["source_run_ids"] = ["run-1", "run-2"]
        with self.assertRaisesRegex(ValueError, "three independent"):
            self.workload.validate_traffic_evidence(contract, evidence)

        @dataclass(frozen=True)
        class Config:
            max_new_tokens: int = 2

        class Engine:
            def __init__(self) -> None:
                self.max_new_tokens = []

            async def add_request(self, request_id, prompt, config):
                self.max_new_tokens.append(config.max_new_tokens)
                for index in range(config.max_new_tokens):
                    yield SimpleNamespace(
                        completion_tokens=index + 1,
                        token_ids=tuple(range(index + 1)),
                        finished=index + 1 == config.max_new_tokens,
                        finish_reason="FINISHED_LENGTH",
                    )

            @staticmethod
            def normalize_finish_reason(reason):
                return "length" if reason == "FINISHED_LENGTH" else reason

        engine = Engine()
        case = {
            "id": "random-shapes",
            "requests": 2,
            "concurrency": 2,
            "arrival": {"mode": "wave"},
        }
        rows = asyncio.run(
            self.workload.run_case_round(
                engine,
                case,
                [("first", 3, 2), ("second", 7, 5)],
                Config(),
                "measure",
                1,
            )
        )
        self.assertEqual(engine.max_new_tokens, [2, 5])
        self.assertEqual(
            [(row["input_tokens"], row["output_tokens"], row["token_count"]) for row in rows],
            [(3, 2, 2), (7, 5, 5)],
        )

    def test_manifest_rejects_malformed_random_length_domains(self) -> None:
        invalid_domains = (
            {"distribution": "uniform", "min": 1, "max": 8},
            {"distribution": "normal", "min": 2, "max": 8},
            {"distribution": "uniform", "min": 2, "max": 8, "seed": 1},
        )
        for output_tokens in invalid_domains:
            manifest = {
                "schema_version": 1,
                "seed": 1,
                "warmup_rounds": 0,
                "measure_rounds": 1,
                "cases": [
                    {
                        "id": "bad",
                        "requests": 1,
                        "concurrency": 1,
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                    }
                ],
            }
            with self.subTest(output_tokens=output_tokens), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "manifest.json"
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.workload.load_manifest(path)

    def test_manifest_rejects_output_too_short_for_tpot(self) -> None:
        manifest = {
            "schema_version": 1,
            "seed": 1,
            "warmup_rounds": 0,
            "measure_rounds": 1,
            "cases": [
                {
                    "id": "bad",
                    "requests": 1,
                    "concurrency": 1,
                    "input_tokens": 1,
                    "output_tokens": 1,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least two output tokens"):
                self.workload.load_manifest(path)

    def test_arrival_offsets_cover_fixed_poisson_burst_on_off_and_trace(self) -> None:
        base = {"requests": 5, "concurrency": 2}
        fixed = self.workload.arrival_offsets(
            {**base, "arrival": {"mode": "fixed_qps", "qps": 2}}, 1
        )
        self.assertEqual(fixed, [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertEqual(
            self.workload.arrival_offsets(
                {**base, "arrival": {"mode": "burst", "burst_size": 2, "interval_ms": 100}},
                1,
            ),
            [0.0, 0.0, 0.1, 0.1, 0.2],
        )
        self.assertEqual(
            self.workload.arrival_offsets(
                {**base, "arrival": {"mode": "on_off", "qps": 10, "on_ms": 200, "off_ms": 300}},
                1,
            ),
            [0.0, 0.1, 0.5, 0.6, 1.0],
        )
        self.assertEqual(
            self.workload.arrival_offsets(
                {**base, "arrival": {"mode": "trace", "offsets_ms": [0, 7, 20, 21, 80]}},
                1,
            ),
            [0.0, 0.007, 0.02, 0.021, 0.08],
        )
        poisson_a = self.workload.arrival_offsets(
            {**base, "arrival": {"mode": "poisson", "qps": 3}}, 42
        )
        poisson_b = self.workload.arrival_offsets(
            {**base, "arrival": {"mode": "poisson", "qps": 3}}, 42
        )
        self.assertEqual(poisson_a, poisson_b)
        self.assertEqual(poisson_a[0], 0.0)
        self.assertEqual(poisson_a, sorted(poisson_a))

    def test_manifest_rejects_malformed_trace_arrival(self) -> None:
        manifest = {
            "schema_version": 1,
            "seed": 1,
            "warmup_rounds": 0,
            "measure_rounds": 1,
            "cases": [
                {
                    "id": "bad-trace",
                    "requests": 2,
                    "concurrency": 2,
                    "input_tokens": 1,
                    "output_tokens": 2,
                    "arrival": {"mode": "trace", "offsets_ms": [10, 0]},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trace offsets_ms"):
                self.workload.load_manifest(path)

    def test_summary_uses_measured_rows_and_nearest_rank_percentiles(self) -> None:
        rows = [
            {
                "phase": "warmup",
                "case": "one",
                "ttft_ms": 1000.0,
                "tpot_ms": 1000.0,
                "e2el_ms": 1000.0,
            },
            *[
                {
                    "phase": "measure",
                    "case": "one",
                    "ttft_ms": float(value),
                    "tpot_ms": float(value * 2),
                    "e2el_ms": float(value * 3),
                    "round": 1,
                    "output_tokens": 2,
                    "request_completed_offset_ms": float(value * 10),
                }
                for value in range(1, 5)
            ],
        ]
        summary = self.validation.summarize(rows)
        self.assertEqual(summary["request_count"], 4)
        self.assertEqual(summary["overall"]["ttft_ms"]["mean"], 2.5)
        self.assertEqual(summary["overall"]["ttft_ms"]["p50"], 2.0)
        self.assertEqual(summary["overall"]["ttft_ms"]["p95"], 4.0)
        self.assertEqual(summary["overall"]["ttft_ms"]["p99"], 4.0)
        self.assertEqual(summary["traffic"]["overall"]["requests_per_second"]["mean"], 100.0)
        self.assertEqual(
            summary["traffic"]["overall"]["output_tokens_per_second"]["mean"],
            200.0,
        )

    def test_serving_command_preserves_venv_python_symlink_path(self) -> None:
        args = SimpleNamespace(
            python=Path("/tmp/ci-python"),
            ptoas_root=Path("/tmp/ptoas"),
            manifest=Path("/tmp/manifest.json"),
            traffic_evidence=Path("/tmp/traffic-evidence.json"),
            model=Path("/tmp/model"),
            device=2,
            max_model_len=512,
            max_num_seqs=16,
            max_num_batched_tokens=4096,
            ring_dep_pool=262144,
            ring_task_window=262144,
            ring_heap=1073741824,
        )
        command = self.validation.serving_command(args, Path("/tmp/results.jsonl"))
        self.assertEqual(command[0], "/tmp/ci-python")
        self.assertEqual(command[1], str(WORKLOAD))
        self.assertIn("/tmp/traffic-evidence.json", command)

    def test_threshold_checks_each_case_and_each_statistic(self) -> None:
        metric = {
            stat: {
                "native_a_ms": 100.0,
                "simulator_ms": 100.0,
                "native_b_ms": 100.0,
                "native_midpoint_ms": 100.0,
                "simulator_error_pct": 0.0,
                "native_drift_pct": 0.0,
            }
            for stat in self.validation.STATS
        }
        scope = {name: json.loads(json.dumps(metric)) for name in self.validation.METRICS}
        comparison = {"overall": scope, "cases": {"one": json.loads(json.dumps(scope))}}
        self.assertTrue(self.validation.all_within_threshold(comparison))
        comparison["cases"]["one"]["tpot_ms"]["p95"]["simulator_error_pct"] = 5.01
        self.assertFalse(self.validation.all_within_threshold(comparison))


if __name__ == "__main__":
    unittest.main()
