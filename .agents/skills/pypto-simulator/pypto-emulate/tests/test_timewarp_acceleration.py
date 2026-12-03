from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "pypto-emulate" / "scripts" / "analyze_timewarp_acceleration.py"


class TimewarpAccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("analyze_timewarp_acceleration", SCRIPT)
        assert spec and spec.loader
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    @staticmethod
    def workload(*, phase_ms: float, total_ms: float, prompt: str = "same") -> dict:
        return {
            "requests": [{"request": {"prompt": prompt, "max_tokens": 2}}],
            "request_execution": {
                "phase_wall_ms": phase_ms,
                "requested_concurrency": 1,
            },
            "wall_duration_ms": total_ms,
            "evidence_eligible": True,
        }

    @staticmethod
    def trace(*, overrun_ns: int = 0) -> list[dict]:
        return [
            {"event": "timekeeper_start", "wall_ns": 1, "virtual_ns": 1},
            {"event": "measurement_begin", "wall_ns": 100, "virtual_ns": 1000},
            {
                "event": "graph",
                "wall_ns": 200,
                "virtual_ns": 1100,
                "finish_ns": 2100,
            },
            {
                "event": "step_deliver",
                "wall_ns": 300,
                "virtual_ns": 2100,
                "deadline_ns": 2100,
                "jumped_ns": 800,
                "overrun_ns": overrun_ns,
            },
        ]

    def test_reports_workload_and_virtual_acceleration(self) -> None:
        result = self.module.analyze(
            self.workload(phase_ms=1000, total_ms=2000),
            self.workload(phase_ms=250, total_ms=1000),
            self.trace(),
        )
        self.assertEqual(result["status"], "strict_eligible")
        self.assertEqual(result["acceleration"]["native_over_timewarp_workload"], 4.0)
        self.assertEqual(result["acceleration"]["native_over_timewarp_cold_total"], 2.0)
        self.assertEqual(result["acceleration"]["virtual_horizon_over_trace_wall"], 5.5)
        self.assertFalse(result["native_wall_timing_used_by_duration_model"])

    def test_deadline_overrun_is_diagnostic_only(self) -> None:
        result = self.module.analyze(
            self.workload(phase_ms=1000, total_ms=2000),
            self.workload(phase_ms=250, total_ms=1000),
            self.trace(overrun_ns=1),
        )
        self.assertEqual(result["status"], "diagnostic_only")
        self.assertEqual(result["deadline_overrun_count"], 1)

    def test_rejects_request_identity_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "request identities differ"):
            self.module.analyze(
                self.workload(phase_ms=1000, total_ms=2000, prompt="native"),
                self.workload(phase_ms=250, total_ms=1000, prompt="timewarp"),
                self.trace(),
            )

    def test_rejects_missing_measurement_boundary(self) -> None:
        with self.assertRaisesRegex(ValueError, "measurement_begin"):
            self.module.analyze(
                self.workload(phase_ms=1000, total_ms=2000),
                self.workload(phase_ms=250, total_ms=1000),
                [{"event": "timekeeper_start", "wall_ns": 1, "virtual_ns": 1}],
            )


if __name__ == "__main__":
    unittest.main()
