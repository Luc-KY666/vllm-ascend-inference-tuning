#!/usr/bin/env python3
"""Audit exact traffic control features against a strict simulation plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


class CoverageError(RuntimeError):
    pass


def read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CoverageError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise CoverageError(f"JSON root must be an object: {path}")
    return value


def canonical_features(value: Any) -> str:
    if not isinstance(value, dict):
        raise CoverageError("features must be an object")
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def plan_feature_index(plan: dict[str, Any]) -> dict[tuple[str, str], set[int]]:
    coverage = plan.get("coverage")
    if not isinstance(coverage, dict) or coverage.get("strict_ready") is not True:
        raise CoverageError("simulation plan is not strict_ready")
    models = plan.get("kernel_models")
    if not isinstance(models, list):
        raise CoverageError("simulation plan kernel_models must be an array")
    index: dict[tuple[str, str], set[int]] = {}
    for model in models:
        if not isinstance(model, dict) or model.get("declared_inactive") is True:
            continue
        program = str(model.get("program", ""))
        func_id = model.get("func_id")
        if not program or not isinstance(func_id, int):
            continue
        variants = model.get("feature_variants", [])
        if not isinstance(variants, list):
            raise CoverageError(f"{program}:{func_id} feature_variants must be an array")
        for variant in variants:
            if not isinstance(variant, dict):
                continue
            key = (program, canonical_features(variant.get("features")))
            index.setdefault(key, set()).add(func_id)
    return index


def audit(plan: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != 1:
        raise CoverageError("traffic feature manifest must use schema_version 1")
    if manifest.get("kind") != "pypto_traffic_feature_manifest":
        raise CoverageError("unexpected traffic feature manifest kind")
    required = manifest.get("required_features")
    if not isinstance(required, list) or not required:
        raise CoverageError("traffic feature manifest requires non-empty required_features")

    index = plan_feature_index(plan)
    checks: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for position, item in enumerate(required):
        if not isinstance(item, dict):
            raise CoverageError(f"required_features[{position}] must be an object")
        case_id = str(item.get("case_id", ""))
        program = str(item.get("program", ""))
        if not case_id or not program:
            raise CoverageError(f"required_features[{position}] needs case_id and program")
        features = item.get("features")
        key = (program, canonical_features(features))
        callable_ids = sorted(index.get(key, set()))
        check = {
            "case_id": case_id,
            "program": program,
            "features": features,
            "matched_callable_ids": callable_ids,
            "status": "covered" if callable_ids else "missing_control_family",
        }
        checks.append(check)
        if not callable_ids:
            missing.append(check)

    return {
        "schema_version": 1,
        "kind": "pypto_traffic_plan_coverage",
        "status": "pass" if not missing else "fail_closed",
        "strict_ready": not missing,
        "required_feature_count": len(checks),
        "covered_feature_count": len(checks) - len(missing),
        "missing_feature_count": len(missing),
        "checks": checks,
        "missing": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--traffic-feature-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(read_object(args.plan), read_object(args.traffic_feature_manifest))
    except CoverageError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "required_feature_count", "missing_feature_count")}))
    return 0 if report["strict_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
