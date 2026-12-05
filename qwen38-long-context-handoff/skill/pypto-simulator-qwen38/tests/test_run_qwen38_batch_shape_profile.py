from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "run_qwen38_batch_shape_profile.py"


class Qwen38BatchShapeProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("qwen38_batch_shape_profile", SCRIPT)
        assert spec and spec.loader
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def test_precondition_chunks_use_exact_threshold32_positions(self) -> None:
        self.assertEqual(self.runner.precondition_chunks(0), [])
        self.assertEqual(
            self.runner.precondition_chunks(33),
            [{"position": 0, "tokens": 32}, {"position": 32, "tokens": 1}],
        )
        self.assertEqual(
            self.runner.precondition_chunks(128),
            [
                {"position": 0, "tokens": 32},
                {"position": 32, "tokens": 32},
                {"position": 64, "tokens": 32},
                {"position": 96, "tokens": 32},
            ],
        )

    def test_long_precondition_uses_checkpoint_then_configured_chunks(self) -> None:
        self.assertEqual(
            self.runner.precondition_chunks(16_416, 8_192),
            [
                {"position": 0, "tokens": 32},
                {"position": 32, "tokens": 8_192},
                {"position": 8_224, "tokens": 8_192},
            ],
        )
        self.assertEqual(self.runner.target_dispatch_ordinal(8_224, 8_192), 3)

    def test_target_ordinal_follows_precondition_dispatches(self) -> None:
        self.assertEqual(self.runner.target_dispatch_ordinal(0), 1)
        self.assertEqual(self.runner.target_dispatch_ordinal(1), 2)
        self.assertEqual(self.runner.target_dispatch_ordinal(32), 2)
        self.assertEqual(self.runner.target_dispatch_ordinal(33), 3)
        self.assertEqual(self.runner.target_dispatch_ordinal(128), 5)
        self.assertEqual(self.runner.target_dispatch_ordinal(14_368, 2_048), 9)
        self.assertEqual(self.runner.target_dispatch_ordinal(16_416, 2_048), 10)


if __name__ == "__main__":
    unittest.main()
