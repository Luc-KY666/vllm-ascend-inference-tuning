from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUERY = ROOT / "pypto-latency-model" / "scripts" / "query_latency_lookup.py"


def _load_query():
    spec = importlib.util.spec_from_file_location("query_latency_lookup_test", QUERY)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(key: str, batch: int, tokens: int, duration: float) -> dict[str, str]:
    return {
        "latency_group_key": "group",
        "latency_key": key,
        "features_json": json.dumps(
            {"batch": batch, "phase": "prefill", "tokens": tokens},
            sort_keys=True,
        ),
        "interpolation_axes_json": json.dumps(["batch", "tokens"]),
        "duration_us": str(duration),
        "subslot_durations_json": json.dumps({"AIV0": duration / 2}),
        "block_rank_durations_json": json.dumps(
            {"AIV0": [duration / 4, duration / 2]}
        ),
    }


class QueryLatencyLookupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load_query()
        self.rows = [
            _row("b1-t8", 1, 8, 18.0),
            _row("b1-t16", 1, 16, 26.0),
            _row("b4-t8", 4, 8, 48.0),
            _row("b4-t16", 4, 16, 56.0),
        ]

    def test_exact_lookup_includes_block_rank_distribution(self) -> None:
        result = self.module._query(
            self.rows,
            "group",
            {"batch": 1, "phase": "prefill", "tokens": 8},
        )

        self.assertEqual(result["method"], "exact")
        self.assertEqual(result["duration_us"], 18.0)
        self.assertEqual(result["block_rank_durations_us"], {"AIV0": [4.5, 9.0]})

    def test_bilinear_interpolation_requires_and_uses_all_corners(self) -> None:
        result = self.module._query(
            self.rows,
            "group",
            {"batch": 2, "phase": "prefill", "tokens": 12},
        )

        self.assertEqual(result["method"], "multilinear_complete_measured_cell")
        self.assertEqual(set(result["source_latency_keys"]), {row["latency_key"] for row in self.rows})
        self.assertAlmostEqual(result["duration_us"], 32.0)
        self.assertAlmostEqual(result["subslot_durations_us"]["AIV0"], 16.0)
        self.assertEqual(result["block_rank_durations_us"]["AIV0"], [8.0, 16.0])

    def test_missing_corner_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "incomplete measured interpolation cell"):
            self.module._query(
                self.rows[:-1],
                "group",
                {"batch": 2, "phase": "prefill", "tokens": 12},
            )

    def test_extrapolation_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "extrapolation rejected"):
            self.module._query(
                self.rows,
                "group",
                {"batch": 8, "phase": "prefill", "tokens": 12},
            )

    def test_duplicate_exact_point_is_rejected(self) -> None:
        rows = [dict(row) for row in self.rows]
        duplicate = dict(rows[0])
        duplicate["latency_key"] = "duplicate"
        rows.append(duplicate)

        with self.assertRaisesRegex(ValueError, "duplicate exact feature point"):
            self.module._query(
                rows,
                "group",
                {"batch": 1, "phase": "prefill", "tokens": 8},
            )

    def test_interpolation_without_declared_axes_is_rejected(self) -> None:
        rows = [dict(row) for row in self.rows]
        for row in rows:
            row.pop("interpolation_axes_json")

        with self.assertRaisesRegex(ValueError, "does not declare interpolation axes"):
            self.module._query(
                rows,
                "group",
                {"batch": 2, "phase": "prefill", "tokens": 12},
            )

    def test_inconsistent_block_rank_schema_is_rejected(self) -> None:
        rows = [dict(row) for row in self.rows]
        rows[-1]["block_rank_durations_json"] = json.dumps({"AIV0": [1.0]})

        with self.assertRaisesRegex(ValueError, "inconsistent block-rank schemas"):
            self.module._query(
                rows,
                "group",
                {"batch": 2, "phase": "prefill", "tokens": 12},
            )


if __name__ == "__main__":
    unittest.main()
