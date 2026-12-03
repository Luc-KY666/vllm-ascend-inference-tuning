#!/usr/bin/env python3
"""Query an exported PyPTO latency_lookup.csv by exact or nearby features."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _features(raw: str) -> dict[str, Any]:
    path = Path(raw)
    value = json.loads(path.read_text(encoding="utf-8") if path.is_file() else raw)
    if not isinstance(value, dict):
        raise ValueError("features must be a JSON object")
    return value


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _query(rows: list[dict[str, Any]], group_key: str, features: dict[str, Any]) -> dict[str, Any]:
    points = [row for row in rows if row["latency_group_key"] == group_key]
    if not points:
        raise ValueError(f"latency group not found: {group_key}")
    point_features = [json.loads(row["features_json"]) for row in points]
    if any(set(point) != set(features) for point in point_features):
        raise ValueError("feature schema mismatch")
    exact_matches = [
        row
        for row, point in zip(points, point_features)
        if _canonical(point) == _canonical(features)
    ]
    if len(exact_matches) > 1:
        raise ValueError("duplicate exact feature point")
    if exact_matches:
        exact = exact_matches[0]
        return {
            "method": "exact",
            "source_latency_keys": [exact["latency_key"]],
            "duration_us": float(exact["duration_us"]),
            "subslot_durations_us": json.loads(exact["subslot_durations_json"]),
            "block_rank_durations_us": json.loads(
                exact.get("block_rank_durations_json") or "{}"
            ),
        }

    axis_declarations = {
        tuple(json.loads(row.get("interpolation_axes_json") or "[]"))
        for row in points
    }
    if len(axis_declarations) != 1:
        raise ValueError("latency group has inconsistent interpolation-axis declarations")
    numeric_names = list(next(iter(axis_declarations)))
    if not numeric_names:
        raise ValueError("latency group does not declare interpolation axes")
    if any(name not in features or not _numeric(features[name]) for name in numeric_names):
        raise ValueError("query does not match declared numeric interpolation axes")
    categorical_names = [name for name in features if name not in numeric_names]
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in points:
        point = json.loads(row["features_json"])
        if any(point[name] != features[name] for name in categorical_names):
            continue
        if not all(_numeric(point[name]) for name in numeric_names):
            continue
        candidates.append((point, row))
    if not candidates:
        raise ValueError("no categorical-compatible feature points")
    if not numeric_names:
        raise ValueError("no numeric interpolation axis")

    brackets: dict[str, tuple[float, ...]] = {}
    for name in numeric_names:
        values = sorted({float(point[name]) for point, _ in candidates})
        requested = float(features[name])
        if requested in values:
            brackets[name] = (requested,)
            continue
        lower = [value for value in values if value < requested]
        upper = [value for value in values if value > requested]
        if not lower or not upper:
            raise ValueError(f"extrapolation rejected for feature {name}")
        brackets[name] = (max(lower), min(upper))

    varying_names = [name for name in numeric_names if len(brackets[name]) == 2]
    if not varying_names:
        raise ValueError("ambiguous exact feature point")

    coordinate_rows: dict[tuple[float, ...], list[dict[str, Any]]] = {}
    for point, row in candidates:
        coordinate = tuple(float(point[name]) for name in numeric_names)
        coordinate_rows.setdefault(coordinate, []).append(row)

    selected: list[tuple[dict[str, Any], float]] = []
    missing: list[dict[str, float]] = []
    axes = [brackets[name] for name in numeric_names]
    for coordinate in itertools.product(*axes):
        matches = coordinate_rows.get(tuple(coordinate), [])
        coordinate_object = dict(zip(numeric_names, coordinate))
        if not matches:
            missing.append(coordinate_object)
            continue
        if len(matches) != 1:
            raise ValueError(f"duplicate measured cell corner: {coordinate_object}")
        weight = 1.0
        for name, value in zip(numeric_names, coordinate):
            bounds = brackets[name]
            if len(bounds) == 1:
                continue
            low, high = bounds
            fraction = (float(features[name]) - low) / (high - low)
            weight *= fraction if value == high else 1.0 - fraction
        selected.append((matches[0], weight))
    if missing:
        raise ValueError(f"incomplete measured interpolation cell: missing={missing}")
    if not selected or not math.isclose(sum(weight for _, weight in selected), 1.0):
        raise ValueError("invalid measured interpolation cell weights")

    subslot_values = [json.loads(row["subslot_durations_json"]) for row, _ in selected]
    subslot_schemas = {tuple(sorted(value)) for value in subslot_values}
    if len(subslot_schemas) != 1:
        raise ValueError("interpolation cell has inconsistent subslot schemas")
    subslots = {
        slot: sum(float(value[slot]) * weight for value, (_, weight) in zip(subslot_values, selected))
        for slot in sorted(subslot_values[0])
    }

    block_values = [
        json.loads(row.get("block_rank_durations_json") or "{}")
        for row, _ in selected
    ]
    block_schemas = {
        tuple((slot, len(vector)) for slot, vector in sorted(value.items()))
        for value in block_values
    }
    if len(block_schemas) != 1:
        raise ValueError("interpolation cell has inconsistent block-rank schemas")
    block_ranks = {
        slot: [
            sum(
                float(value[slot][index]) * weight
                for value, (_, weight) in zip(block_values, selected)
            )
            for index in range(len(block_values[0][slot]))
        ]
        for slot in sorted(block_values[0])
    }

    return {
        "method": "multilinear_complete_measured_cell",
        "source_latency_keys": [row["latency_key"] for row, _ in selected],
        "cell_bounds": {
            name: list(brackets[name]) for name in sorted(brackets)
        },
        "duration_us": sum(float(row["duration_us"]) * weight for row, weight in selected),
        "subslot_durations_us": subslots,
        "block_rank_durations_us": block_ranks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--latency-group-key", required=True)
    parser.add_argument("--features-json", required=True)
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8", newline="") as stream:
            result = _query(list(csv.DictReader(stream)), args.latency_group_key, _features(args.features_json))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
