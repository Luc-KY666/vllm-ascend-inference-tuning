#!/usr/bin/env python3
"""Build exact scheduler/traffic evidence from independent clean native runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _load_run(path: Path, contract: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != 1 or record.get("kind") != "pypto_native_traffic_run":
        raise ValueError(f"{path}: not a schema-v1 pypto_native_traffic_run")
    for field in ("workload_contract_sha256", "manifest_sha256"):
        if record.get(field) != contract.get(field):
            raise ValueError(f"{path}: {field} does not match the workload contract")
    if record.get("lease_clean") is not True or record.get("exact_completion") is not True:
        raise ValueError(f"{path}: native run is not lease-clean with exact completion")
    run_id = record.get("id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"{path}: native run id must be a non-empty string")
    base = path.parent
    resolved: dict[str, tuple[Path, str]] = {}
    for field in ("workload", "step_timing"):
        artifact = record.get(field)
        if not isinstance(artifact, dict):
            raise ValueError(f"{path}: missing {field} artifact")
        artifact_path = Path(str(artifact.get("path", "")))
        if not artifact_path.is_absolute():
            artifact_path = (base / artifact_path).resolve()
        expected_sha = artifact.get("sha256")
        if not artifact_path.is_file() or not isinstance(expected_sha, str):
            raise ValueError(f"{path}: invalid {field} artifact")
        actual_sha = _sha256(artifact_path)
        if actual_sha != expected_sha:
            raise ValueError(f"{path}: {field} SHA256 mismatch")
        resolved[field] = (artifact_path, actual_sha)
    workload_document = json.loads(resolved["workload"][0].read_text(encoding="utf-8"))
    workload_contract = workload_document.get("workload_contract")
    if (
        not isinstance(workload_contract, dict)
        or workload_contract.get("workload_contract_sha256")
        != contract.get("workload_contract_sha256")
        or workload_contract.get("manifest_sha256") != contract.get("manifest_sha256")
    ):
        raise ValueError(f"{path}: workload artifact is not bound to the traffic contract")
    rows = [
        json.loads(line)
        for line in resolved["step_timing"][0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    features: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        feature = row.get("selected_features")
        if (
            row.get("schema_version") != 1
            or row.get("evidence_kind") != "native_runner_run_batch_wall"
            or not isinstance(feature, dict)
        ):
            raise ValueError(f"{path}: invalid step timing row {index}")
        features.append(feature)
    if not features:
        raise ValueError(f"{path}: step timing has no scheduler features")
    normalized = {
        "id": run_id,
        "workload_sha256": resolved["workload"][1],
        "step_timing_sha256": resolved["step_timing"][1],
        "lease_clean": True,
        "exact_completion": True,
        "scheduler_steps": len(features),
        "scheduler_sequence_sha256": hashlib.sha256(
            _canonical(features).encode("ascii")
        ).hexdigest(),
        "source_record": str(path),
    }
    return normalized, features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--native-run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    if len(args.native_run) < 3:
        parser.error("at least three --native-run records are required")
    try:
        contract = json.loads(args.contract.resolve().read_text(encoding="utf-8"))
        if contract.get("schema_version") != 1 or contract.get("kind") != "pypto_workload_contract":
            raise ValueError("contract must be a schema-v1 pypto_workload_contract")
        runs: list[dict[str, Any]] = []
        feature_runs: dict[str, set[str]] = defaultdict(set)
        feature_values: dict[str, dict[str, Any]] = {}
        run_ids: set[str] = set()
        workload_hashes: set[str] = set()
        for run_path in args.native_run:
            run, features = _load_run(run_path.resolve(), contract)
            if run["id"] in run_ids or run["workload_sha256"] in workload_hashes:
                raise ValueError("native run IDs and workload SHA256 values must be independent")
            run_ids.add(run["id"])
            workload_hashes.add(run["workload_sha256"])
            runs.append(run)
            for feature in features:
                identity = _canonical(feature)
                feature_values[identity] = feature
                feature_runs[identity].add(run["id"])
        incomplete = {
            identity: sorted(run_ids - sources)
            for identity, sources in feature_runs.items()
            if len(sources) < 3
        }
        if incomplete:
            raise ValueError(
                "scheduler features lack three independent native runs: "
                + _canonical(incomplete)
            )
        scheduler_features = [
            {
                "feature": feature_values[identity],
                "source_run_ids": sorted(feature_runs[identity]),
                "workload_count": len(feature_runs[identity]),
            }
            for identity in sorted(feature_values)
        ]
        evidence = {
            "schema_version": 1,
            "kind": "pypto_traffic_evidence",
            "status": "accepted",
            "evidence_eligible": True,
            "workload_contract_sha256": contract["workload_contract_sha256"],
            "manifest_sha256": contract["manifest_sha256"],
            "native_runs": runs,
            "scheduler_features": scheduler_features,
            "allow_extrapolation": False,
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: cannot build traffic evidence: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(
        json.dumps(
            {
                "output": str(output),
                "native_runs": len(runs),
                "scheduler_features": len(scheduler_features),
                "workload_contract_sha256": contract["workload_contract_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
