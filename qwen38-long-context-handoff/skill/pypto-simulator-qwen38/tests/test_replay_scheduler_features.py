from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_scheduler_features.py"


class ReplaySchedulerFeaturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("qwen38_scheduler_replay", SCRIPT)
        assert spec and spec.loader
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_long_chunk_row_buckets_follow_configured_threshold(self) -> None:
        runner = self.module.ReplayRunner(20_000, 16_384, 4, 8_192)
        buckets = runner._row_buckets(4)
        self.assertEqual(buckets.start, 16)
        self.assertEqual(buckets[-1], 16_384)
        self.assertIn(16_384, buckets)

    def test_short_chunk_row_buckets_preserve_tile_alignment(self) -> None:
        runner = self.module.ReplayRunner(512, 4_096, 16, 32)
        self.assertEqual(list(runner._row_buckets(4)), list(range(16, 129, 16)))


if __name__ == "__main__":
    unittest.main()
