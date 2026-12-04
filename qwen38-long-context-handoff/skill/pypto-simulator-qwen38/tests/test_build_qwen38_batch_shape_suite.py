from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "build_qwen38_batch_shape_suite.py"


class Qwen38BatchShapeSuiteTests(unittest.TestCase):
    def test_builds_exact_v2_homogeneous_cells(self) -> None:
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
                    "--batch",
                    "8",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            suite = json.loads((output / "shape-suite.json").read_text())
        self.assertEqual(len(suite["points"]), 4)
        by_id = {point["id"]: point for point in suite["points"]}
        prefill = by_id["batch2-prefill-p0-t8-complete1"]["features"]
        self.assertEqual(prefill["request_bucket"], 4)
        self.assertEqual(prefill["actual_rows"], 16)
        self.assertEqual(prefill["allocated_rows"], 16)
        self.assertEqual(len(prefill["slot_signature"]), 2)
        decode = by_id["batch8-decode-p8-t1"]["features"]
        self.assertEqual(decode["request_bucket"], 16)
        self.assertEqual(decode["max_position"], 9)
        self.assertEqual(decode["decision_rows"], 64)
        self.assertEqual(
            by_id["batch8-decode-p8-t1"]["latency_features"]["position"], 8
        )
        self.assertEqual(
            [row["state_slot"] for row in decode["slot_signature"]],
            list(range(8)),
        )
        self.assertIn("arrival_mode", suite["latency_coordinates_exclude"])
        self.assertEqual(suite["interpolation_policy"]["batch_axis"], "exact_only")

    def test_power_of_two_inputs_add_chunked_prefill_points(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--output",
                    str(output),
                    "--batch",
                    "1",
                    "--input-tokens",
                    "1",
                    "--input-tokens",
                    "32",
                    "--input-tokens",
                    "33",
                    "--input-tokens",
                    "64",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            suite = json.loads((output / "shape-suite.json").read_text())
        ids = {point["id"] for point in suite["points"]}
        self.assertIn("batch1-prefill-p0-t32-complete0", ids)
        self.assertIn("batch1-prefill-p32-t1-complete1", ids)
        self.assertIn("batch1-prefill-p32-t32-complete1", ids)
        self.assertIn("batch1-decode-p64-t1", ids)
        self.assertEqual(
            suite["input_length_matrix"],
            {
                "power_of_two_anchors": [1, 32, 64],
                "chunk_boundary_anchors": [33],
                "maximum": 64,
            },
        )


if __name__ == "__main__":
    unittest.main()
