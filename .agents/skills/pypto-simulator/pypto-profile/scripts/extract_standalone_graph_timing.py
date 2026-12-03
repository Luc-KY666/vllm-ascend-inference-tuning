#!/usr/bin/env python3
"""Extract rank-complete standalone child graph timing from PyPTO STRACE logs."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_REGISTRATION = re.compile(
    r"Callable registration:.*\bcid=(?P<cid>[0-9]+).*"
    r"\borch_hash=0x(?P<hash>[0-9a-fA-F]+).*\borch_bytes=(?P<bytes>[0-9]+)"
)
_HOST_GRAPH = re.compile(
    r"\bpid=(?P<pid>[0-9]+).*\binv=(?P<inv>[0-9]+)\s+hid=(?P<hash>[0-9a-fA-F]+).*"
    r"\bname=chip\.run\.runner_run\s+ts=[0-9]+\s+"
    r"dur=(?P<duration>[0-9]+)\b"
)
_DEVICE_WALL = re.compile(
    r"\binv=(?P<inv>[0-9]+)\s+hid=(?P<hash>[0-9a-fA-F]+).*"
    r"\bname=chip\.run\.runner_run\.device_wall\s+ts=[0-9]+\s+"
    r"dur=(?P<duration>[0-9]+)\s+clk=dev\s+dev_id=(?P<rank>[0-9]+)\b"
)


def _program_sizes(output_dir: Path) -> dict[int, str]:
    next_levels = output_dir / "next_levels"
    if not next_levels.is_dir():
        raise ValueError(f"compiled output has no next_levels directory: {output_dir}")
    result: dict[int, str] = {}
    for program_dir in sorted(next_levels.iterdir()):
        if not program_dir.is_dir():
            continue
        binaries = sorted((program_dir / "orchestration").glob("*.so"))
        if len(binaries) != 1:
            raise ValueError(
                f"program {program_dir.name} needs exactly one orchestration shared object"
            )
        size = binaries[0].stat().st_size
        if size in result:
            raise ValueError(
                f"ambiguous orchestration byte identity {size}: "
                f"{result[size]} and {program_dir.name}"
            )
        result[size] = program_dir.name
    if not result:
        raise ValueError(f"compiled output has no child orchestration binaries: {output_dir}")
    return result


def _step_records(path: Path) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("step timing evidence is empty")
    for index, record in enumerate(records, 1):
        if not isinstance(record.get("selected_features"), dict):
            raise ValueError(f"step timing row {index} has no selected_features object")
        if type(record.get("feature_ordinal")) is not int:
            raise ValueError(f"step timing row {index} has no integer feature_ordinal")
        if type(record.get("measurement_eligible")) is not bool:
            raise ValueError(f"step timing row {index} has no boolean measurement_eligible")
    return records


def extract_graph_timing(
    server_log: Path,
    step_timing: Path,
    compiled_output: Path,
    logical_ranks: tuple[int, ...],
    *,
    measured_only: bool,
) -> list[dict[str, Any]]:
    sizes = _program_sizes(compiled_output)
    lines = server_log.read_text(encoding="utf-8", errors="replace").splitlines()
    hash_to_program: dict[str, str] = {}
    registration_evidence: dict[str, dict[str, Any]] = {}
    for line in lines:
        match = _REGISTRATION.search(line)
        if match is None:
            continue
        size = int(match.group("bytes"))
        program = sizes.get(size)
        if program is None:
            continue
        identity = match.group("hash").lower()
        prior = hash_to_program.get(identity)
        if prior is not None and prior != program:
            raise ValueError(f"orchestration hash {identity} maps to multiple programs")
        hash_to_program[identity] = program
        registration_evidence[identity] = {
            "cid": int(match.group("cid")),
            "orch_bytes": size,
            "orchestration_hash": identity,
        }
    missing = sorted(set(sizes.values()) - set(hash_to_program.values()))
    if missing:
        raise ValueError(f"server log has no exact registration identity for programs {missing}")

    host_walls: dict[tuple[int, str], dict[int, int]] = defaultdict(dict)
    device_walls: dict[tuple[int, str], dict[int, int]] = defaultdict(dict)
    for line in lines:
        host_match = _HOST_GRAPH.search(line)
        if host_match is not None:
            identity = host_match.group("hash").lower()
            if identity in hash_to_program:
                key = (int(host_match.group("inv")), identity)
                host_walls.setdefault(key, {})[host_match.group("pid")] = int(
                    host_match.group("duration")
                )
        match = _DEVICE_WALL.search(line)
        if match is None:
            continue
        identity = match.group("hash").lower()
        if identity not in hash_to_program:
            continue
        key = (int(match.group("inv")), identity)
        rank = int(match.group("rank"))
        if rank in device_walls[key]:
            raise ValueError(f"duplicate device wall for invocation {key[0]}, rank {rank}")
        device_walls[key][rank] = int(match.group("duration"))
    if not device_walls:
        raise ValueError("server log has no matching child device-wall spans")
    if not host_walls:
        raise ValueError("server log has no matching host L3 graph spans")

    expected_ranks = set(logical_ranks)
    ordered: list[dict[str, Any]] = []
    for (invocation, identity), by_rank in sorted(device_walls.items()):
        if set(by_rank) != expected_ranks:
            raise ValueError(
                f"invocation {invocation}/{identity} ranks {sorted(by_rank)} "
                f"do not match {sorted(expected_ranks)}"
            )
        host_by_pid = host_walls.get((invocation, identity), {})
        if len(host_by_pid) != len(expected_ranks):
            raise ValueError(
                f"invocation {invocation}/{identity} has {len(host_by_pid)} host graph spans, "
                f"expected {len(expected_ranks)}"
            )
        host_values = sorted(host_by_pid.values())
        host_rank_wall = {
            str(rank): host_values[index] / 1000.0
            for index, rank in enumerate(logical_ranks)
        }
        device_rank_wall = {
            str(rank): by_rank[rank] / 1000.0 for rank in logical_ranks
        }
        ordered.append(
            {
                "program": hash_to_program[identity],
                "invocation": invocation,
                "rank_wall_us": host_rank_wall,
                "device_rank_wall_us": device_rank_wall,
                "wall_us": max(host_values) / 1000.0,
                **registration_evidence[identity],
            }
        )

    programs = set(sizes.values())
    steps = _step_records(step_timing)
    if len(ordered) != len(steps) * len(programs):
        raise ValueError(
            f"graph/step cardinality mismatch: {len(ordered)} child invocations for "
            f"{len(steps)} steps x {len(programs)} programs"
        )
    output: list[dict[str, Any]] = []
    width = len(programs)
    for step_index, step in enumerate(steps):
        chunk = ordered[step_index * width : (step_index + 1) * width]
        observed = {record["program"] for record in chunk}
        if observed != programs or len(observed) != len(chunk):
            raise ValueError(
                f"step {step_index + 1} child set {sorted(observed)} "
                f"does not match {sorted(programs)}"
            )
        if measured_only and not step["measurement_eligible"]:
            continue
        exact_features = dict(step["selected_features"])
        if "slot_signature" in step:
            exact_features["slot_signature"] = step["slot_signature"]
        if "batch_shape_schema" in step:
            exact_features["batch_shape_schema"] = step["batch_shape_schema"]
        for record in chunk:
            output.append(
                {
                    "schema_version": 1,
                    "program": record["program"],
                    "wall_us": record["wall_us"],
                    "rank_wall_us": record["rank_wall_us"],
                    "device_rank_wall_us": record["device_rank_wall_us"],
                    "selected_features": exact_features,
                    "feature_ordinal": step["feature_ordinal"],
                    "measurement_eligible": step["measurement_eligible"],
                    "evidence_kind": "native_l3_graph_wall_rank_max",
                    "source_invocation": record["invocation"],
                    "registration": {
                        "cid": record["cid"],
                        "orch_bytes": record["orch_bytes"],
                        "orchestration_hash": record["orchestration_hash"],
                    },
                }
            )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--step-timing", type=Path, required=True)
    parser.add_argument("--compiled-output", type=Path, required=True)
    parser.add_argument("--logical-rank", type=int, action="append", required=True)
    parser.add_argument("--include-warmup", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ranks = tuple(args.logical_rank)
    if len(ranks) != len(set(ranks)) or any(rank < 0 for rank in ranks):
        raise ValueError("logical ranks must be unique non-negative integers")
    if args.output.exists():
        raise FileExistsError(f"refusing existing output: {args.output}")
    records = extract_graph_timing(
        args.server_log.resolve(),
        args.step_timing.resolve(),
        args.compiled_output.resolve(),
        ranks,
        measured_only=not args.include_warmup,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" for record in records),
        encoding="ascii",
    )
    print(json.dumps({"output": str(args.output.resolve()), "records": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
