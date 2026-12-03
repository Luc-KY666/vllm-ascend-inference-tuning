from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_traffic_plan_coverage.py"


def load_module():
    spec = importlib.util.spec_from_file_location("audit_traffic_plan_coverage_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrafficPlanCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coverage = load_module()

    @staticmethod
    def plan() -> dict:
        return {
            "coverage": {"strict_ready": True},
            "kernel_models": [
                {
                    "program": "model_fwd",
                    "func_id": 7,
                    "feature_variants": [
                        {
                            "features": {
                                "phase": "prefill",
                                "effective_batch": 2,
                                "shape_kind": "homogeneous",
                            }
                        }
                    ],
                },
                {
                    "program": "model_fwd",
                    "func_id": 8,
                    "declared_inactive": True,
                    "feature_variants": [],
                },
            ],
        }

    @staticmethod
    def manifest(features: dict) -> dict:
        return {
            "schema_version": 1,
            "kind": "pypto_traffic_feature_manifest",
            "required_features": [
                {"case_id": "case-a", "program": "model_fwd", "features": features}
            ],
        }

    def test_exact_feature_family_is_covered(self) -> None:
        report = self.coverage.audit(
            self.plan(),
            self.manifest(
                {
                    "effective_batch": 2,
                    "shape_kind": "homogeneous",
                    "phase": "prefill",
                }
            ),
        )
        self.assertTrue(report["strict_ready"])
        self.assertEqual(report["checks"][0]["matched_callable_ids"], [7])

    def test_ragged_feature_does_not_fall_back_to_homogeneous(self) -> None:
        report = self.coverage.audit(
            self.plan(),
            self.manifest(
                {
                    "phase": "prefill",
                    "effective_batch": 2,
                    "shape_kind": "ragged",
                }
            ),
        )
        self.assertFalse(report["strict_ready"])
        self.assertEqual(report["missing_feature_count"], 1)
        self.assertEqual(report["status"], "fail_closed")

    def test_non_strict_plan_is_rejected(self) -> None:
        plan = self.plan()
        plan["coverage"]["strict_ready"] = False
        with self.assertRaisesRegex(self.coverage.CoverageError, "not strict_ready"):
            self.coverage.audit(
                plan,
                self.manifest(
                    {
                        "phase": "prefill",
                        "effective_batch": 2,
                        "shape_kind": "homogeneous",
                    }
                ),
            )


if __name__ == "__main__":
    unittest.main()
