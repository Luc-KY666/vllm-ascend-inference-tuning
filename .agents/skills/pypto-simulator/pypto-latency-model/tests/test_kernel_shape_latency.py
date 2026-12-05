from __future__ import annotations

import sys
import unittest
from pathlib import Path

COMMON = Path(__file__).resolve().parents[2] / "pypto-common"
sys.path.insert(0, str(COMMON))

from kernel_shape_latency import KernelShapeResolutionError, resolve_kernel_shape


def _group(key: str, name: str, shapes: list[list[int]], duration: float) -> dict:
    return {
        "kernel_shape_key": key,
        "signature": {"kernel_name": name, "ordered_input_shapes": shapes},
        "confidence": "measured",
        "median_duration_us": duration,
    }


class KernelShapeLatencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = {
            "groups": [
                _group("low", "attention", [[4096, 128], [32]], 40.0),
                _group("high", "attention", [[12288, 128], [96]], 120.0),
                _group("other", "other", [[8192, 128], [64]], 999.0),
                {
                    "kernel_shape_key": "conditioned",
                    "signature": {
                        "kernel_name": "paged_attention",
                        "ordered_input_shapes": [[4], [32, 157]],
                    },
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
                },
            ],
            "shape_interpolation": {
                "method": "collinear_ordered_input_shapes_linear_v1",
                "kernel_names": ["attention"],
            },
        }

    def test_exact_shape_wins(self) -> None:
        result = resolve_kernel_shape(
            self.model,
            {"kernel_name": "attention", "ordered_input_shapes": [[4096, 128], [32]]},
            "median",
        )
        self.assertEqual(result["method"], "exact_kernel_shape")
        self.assertEqual(result["duration_us"], 40.0)

    def test_collinear_shape_interpolation_uses_only_same_kernel(self) -> None:
        result = resolve_kernel_shape(
            self.model,
            {"kernel_name": "attention", "ordered_input_shapes": [[8192, 128], [64]]},
            "median",
        )
        self.assertEqual(result["method"], "collinear_ordered_input_shapes_linear_v1")
        self.assertEqual(result["source_kernel_shape_keys"], ["low", "high"])
        self.assertEqual(result["fraction"], 0.5)
        self.assertEqual(result["duration_us"], 80.0)

    def test_exact_latency_context_selects_duration_without_changing_operator_identity(self) -> None:
        signature = {
            "kernel_name": "paged_attention",
            "ordered_input_shapes": [[4], [32, 157]],
        }
        low = resolve_kernel_shape(self.model, signature, "median", {"position": 32})
        high = resolve_kernel_shape(
            self.model, signature, "median", {"position": 14_368}
        )
        self.assertEqual(low["method"], "exact_kernel_shape_and_latency_context")
        self.assertEqual(low["duration_us"], 1_100.0)
        self.assertEqual(high["duration_us"], 13_000.0)

    def test_conditioned_duration_rejects_missing_context(self) -> None:
        signature = {
            "kernel_name": "paged_attention",
            "ordered_input_shapes": [[4], [32, 157]],
        }
        with self.assertRaisesRegex(KernelShapeResolutionError, "context is required"):
            resolve_kernel_shape(self.model, signature, "median")
        with self.assertRaisesRegex(KernelShapeResolutionError, "missing exact"):
            resolve_kernel_shape(
                self.model, signature, "median", {"position": 8_224}
            )

    def test_context_rejects_legacy_unconditioned_exact_group(self) -> None:
        signature = {
            "kernel_name": "attention",
            "ordered_input_shapes": [[4096, 128], [32]],
        }
        with self.assertRaisesRegex(
            KernelShapeResolutionError, "requires conditioned model evidence"
        ):
            resolve_kernel_shape(
                self.model,
                signature,
                "median",
                {"position": 32},
            )

    def test_context_rejects_shape_interpolation(self) -> None:
        with self.assertRaisesRegex(
            KernelShapeResolutionError, "exact conditioned kernel shape"
        ):
            resolve_kernel_shape(
                self.model,
                {
                    "kernel_name": "attention",
                    "ordered_input_shapes": [[8192, 128], [64]],
                },
                "median",
                {"position": 8_224},
            )

    def test_empty_context_is_rejected_for_unconditioned_group(self) -> None:
        with self.assertRaisesRegex(KernelShapeResolutionError, "non-empty object"):
            resolve_kernel_shape(
                self.model,
                {
                    "kernel_name": "attention",
                    "ordered_input_shapes": [[4096, 128], [32]],
                },
                "median",
                {},
            )

    def test_non_collinear_shape_is_rejected(self) -> None:
        with self.assertRaisesRegex(KernelShapeResolutionError, "collinear bracket"):
            resolve_kernel_shape(
                self.model,
                {"kernel_name": "attention", "ordered_input_shapes": [[8192, 128], [80]]},
                "median",
            )

    def test_extrapolation_is_rejected(self) -> None:
        with self.assertRaisesRegex(KernelShapeResolutionError, "collinear bracket"):
            resolve_kernel_shape(
                self.model,
                {"kernel_name": "attention", "ordered_input_shapes": [[16384, 128], [128]]},
                "median",
            )

    def test_undeclared_kernel_interpolation_is_rejected(self) -> None:
        with self.assertRaisesRegex(KernelShapeResolutionError, "missing exact"):
            resolve_kernel_shape(
                self.model,
                {"kernel_name": "other", "ordered_input_shapes": [[4096, 128], [32]]},
                "median",
            )


if __name__ == "__main__":
    unittest.main()
