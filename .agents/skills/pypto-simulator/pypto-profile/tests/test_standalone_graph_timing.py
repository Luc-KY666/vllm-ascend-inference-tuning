from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_standalone_graph_timing.py"


def load_module():
    spec = importlib.util.spec_from_file_location("extract_standalone_graph_timing_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StandaloneGraphTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module()

    def _fixture(self, root: Path, *, omit_rank: bool = False):
        compiled = root / "compiled"
        for name, size in (("model_fwd", 101), ("packed_greedy_fwd", 37)):
            directory = compiled / "next_levels" / name / "orchestration"
            directory.mkdir(parents=True)
            (directory / f"{name}.so").write_bytes(b"x" * size)
        log = root / "server.log"
        lines = [
            "Callable registration: device=0 cid=0 orch_hash=0xaaaa orch_bytes=101",
            "Callable registration: device=0 cid=1 orch_hash=0xbbbb orch_bytes=37",
        ]
        for invocation, identity, base in (
            (10, "aaaa", 100_000),
            (11, "bbbb", 10_000),
            (12, "aaaa", 120_000),
            (13, "bbbb", 12_000),
        ):
            ranks = (0,) if omit_rank and invocation == 12 else (0, 1)
            for rank in ranks:
                lines.append(
                    f"pid={1000 + rank} inv={invocation} hid={identity} depth=1 "
                    f"name=chip.run.runner_run ts=0 dur={base + 3000 + rank * 1000}"
                )
                lines.append(
                    f"inv={invocation} hid={identity} depth=2 "
                    f"name=chip.run.runner_run.device_wall ts=0 "
                    f"dur={base + rank * 1000} clk=dev dev_id={rank}"
                )
        log.write_text("\n".join(lines) + "\n", encoding="ascii")
        steps = root / "steps.jsonl"
        features = {"program": "target", "phase": "prefill", "effective_batch": 16}
        steps.write_text(
            "".join(
                json.dumps(
                    {
                        "selected_features": features,
                        "feature_ordinal": ordinal,
                        "measurement_eligible": ordinal > 1,
                    }
                )
                + "\n"
                for ordinal in (1, 2)
            ),
            encoding="ascii",
        )
        return log, steps, compiled

    def test_extracts_measured_rank_max_for_complete_child_sets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log, steps, compiled = self._fixture(Path(temporary))
            records = self.module.extract_graph_timing(
                log, steps, compiled, (0, 1), measured_only=True
            )
        self.assertEqual([record["program"] for record in records], ["model_fwd", "packed_greedy_fwd"])
        self.assertEqual([record["wall_us"] for record in records], [124.0, 16.0])
        self.assertTrue(all(record["feature_ordinal"] == 2 for record in records))
        self.assertTrue(
            all(record["evidence_kind"] == "native_l3_graph_wall_rank_max" for record in records)
        )

    def test_rejects_missing_rank_wall(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log, steps, compiled = self._fixture(Path(temporary), omit_rank=True)
            with self.assertRaisesRegex(ValueError, "do not match"):
                self.module.extract_graph_timing(
                    log, steps, compiled, (0, 1), measured_only=True
                )


if __name__ == "__main__":
    unittest.main()
