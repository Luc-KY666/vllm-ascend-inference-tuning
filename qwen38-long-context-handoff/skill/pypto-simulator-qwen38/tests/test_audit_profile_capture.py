from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_profile_capture.py"


class ProfileCaptureAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("audit_profile_capture", SCRIPT)
        assert spec and spec.loader
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    @staticmethod
    def direct() -> dict:
        slots = [
            {
                "request_id": f"request-{index}",
                "phase": "prefill",
                "position": 14_368,
                "tokens": 2_048,
                "completes_prefill": True,
            }
            for index in range(2)
        ]
        return {
            "status": "complete",
            "shape": {
                "batch": 2,
                "query_tokens": 2_048,
                "prefix_tokens": 14_368,
                "phase": "prefill",
            },
            "target_dispatch_ordinal": 9,
            "target_slots": slots,
        }

    @staticmethod
    def dispatch(position: int = 14_368, ordinal: int = 9) -> dict:
        return {
            "program": "target",
            "captured": True,
            "dispatch_ordinal": ordinal,
            "capture_dirs": ["/tmp/rank0/d0"],
            "features": {
                "phase": "prefill",
                "effective_batch": 2,
                "actual_rows": 4_096,
                "max_request_tokens": 2_048,
                "max_position": position + 2_048,
                "slot_signature": [
                    {
                        "slot_index": index,
                        "phase": "prefill",
                        "token_count": 2_048,
                        "position": position,
                        "end_position": position + 2_048,
                        "completes_prefill": True,
                        "sampling": "greedy",
                        "state_slot": index,
                    }
                    for index in range(2)
                ],
            },
        }

    def test_accepts_exact_long_position_capture(self) -> None:
        report = self.module.audit_capture(
            self.direct(),
            [self.dispatch()],
            batch=2,
            query_tokens=2_048,
            prefix_tokens=14_368,
            phase="prefill",
            expected_ordinal=9,
        )
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["errors"], [])

    def test_rejects_historical_p32_capture(self) -> None:
        report = self.module.audit_capture(
            self.direct(),
            [self.dispatch(position=32, ordinal=2)],
            batch=2,
            query_tokens=2_048,
            prefix_tokens=14_368,
            phase="prefill",
            expected_ordinal=9,
        )
        self.assertEqual(report["status"], "rejected")
        self.assertTrue(any("ordinal" in error for error in report["errors"]))
        self.assertTrue(any("slot signature" in error for error in report["errors"]))

    def test_rejects_multiple_captured_target_dispatches(self) -> None:
        report = self.module.audit_capture(
            self.direct(),
            [self.dispatch(), self.dispatch()],
            batch=2,
            query_tokens=2_048,
            prefix_tokens=14_368,
            phase="prefill",
            expected_ordinal=9,
        )
        self.assertEqual(report["status"], "rejected")
        self.assertIn("expected exactly one captured target dispatch, found 2", report["errors"])


if __name__ == "__main__":
    unittest.main()
