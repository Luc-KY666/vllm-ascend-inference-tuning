#!/usr/bin/env python3
"""Compile a benchmark manifest into an exact deterministic traffic contract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[2] / "pypto-emulate" / "scripts" / "run_streaming_benchmark.py"


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("pypto_streaming_benchmark_contract", BENCHMARK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark module: {BENCHMARK}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    try:
        benchmark = _load_benchmark()
        manifest = benchmark.load_manifest(manifest_path)
        manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        contract = benchmark.build_workload_contract(manifest, manifest_sha256)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"error: cannot compile traffic contract: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(
        json.dumps(
            {
                "output": str(output),
                "manifest_sha256": manifest_sha256,
                "workload_contract_sha256": contract["workload_contract_sha256"],
                "cases": len(contract["cases"]),
                "simulation_eligible": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
