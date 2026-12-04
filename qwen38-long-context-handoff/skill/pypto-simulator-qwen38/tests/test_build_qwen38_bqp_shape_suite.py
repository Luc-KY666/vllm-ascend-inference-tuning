from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "build_qwen38_bqp_shape_suite.py"


class Qwen38BqpShapeSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("qwen38_bqp_suite", SCRIPT)
        assert spec and spec.loader
        cls.builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.builder)

    def test_prefix_anchors_bound_every_kv_block_regime(self) -> None:
        anchors = self.builder.prefix_anchors(32)
        for expected in (0, 96, 97, 224, 225, 352, 353, 478):
            self.assertIn(expected, anchors)
        by_block = {}
        for prefix in anchors:
            block = (prefix + 32 + 127) // 128
            by_block.setdefault(block, []).append(prefix)
        self.assertEqual(sorted(by_block), [1, 2, 3, 4])
        self.assertTrue(all(len(values) >= 2 for values in by_block.values()))

    def test_suite_can_declare_query_tokens_as_interpolation_axis(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--output",
                    str(output),
                    "--batch",
                    "2",
                    "--query-tokens",
                    "1",
                    "--query-tokens",
                    "2",
                    "--query-tokens",
                    "4",
                    "--query-tokens",
                    "8",
                    "--interpolate-query-tokens",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            suite = json.loads((output / "shape-suite.json").read_text())
        policy = suite["interpolation_policy"]
        self.assertEqual(policy["numeric_axes"], ["position", "tokens_per_slot"])
        self.assertEqual(policy["exact_coordinates"], ["effective_batch"])
        self.assertNotIn("tokens_per_slot", policy["categorical_guards"])
        self.assertIn("validation-only", policy["withheld_policy"])
        self.assertTrue(
            all(point["interpolation_axes"] == ["position", "tokens_per_slot"] for point in suite["points"])
        )
        self.assertEqual(
            sorted({point["latency_features"]["tokens_per_slot"] for point in suite["points"]}),
            [1, 2, 4, 8],
        )

    def test_suite_uses_exact_bq_and_prefix_only_interpolation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--output",
                    str(output),
                    "--batch",
                    "2",
                    "--query-tokens",
                    "1",
                    "--query-tokens",
                    "8",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            suite = json.loads((output / "shape-suite.json").read_text())
        self.assertEqual(suite["profile_load"], "direct_tensor_parallel_runner")
        self.assertFalse(suite["traffic_coordinates_used_for_latency"])
        self.assertEqual(suite["interpolation_policy"]["numeric_axes"], ["position"])
        self.assertEqual(
            suite["interpolation_policy"]["exact_coordinates"],
            ["effective_batch", "tokens_per_slot"],
        )
        decode = [point for point in suite["points"] if point["phase"] == "decode"]
        self.assertTrue(decode)
        self.assertTrue(all(point["features"]["max_request_tokens"] == 1 for point in decode))
        self.assertTrue(all(point["features"]["prefill_chunk_limit"] == 32 for point in suite["points"]))


if __name__ == "__main__":
    unittest.main()
