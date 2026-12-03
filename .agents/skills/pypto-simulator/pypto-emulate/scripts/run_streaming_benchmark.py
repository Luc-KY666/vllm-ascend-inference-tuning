#!/usr/bin/env python3
"""Run a manifest-driven streaming benchmark through one pypto-serving engine."""

from __future__ import annotations

import argparse
import atexit
import asyncio
import contextlib
import hashlib
import json
import mmap
import os
import random
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

WORDS = (" and", " the", " a", " to", " in", " of", " for", " with", " from", " on", " at", " is")
_TIMEWARP_CLOCK_STRUCT = struct.Struct("=Qq")
_TIMEWARP_CLOCK: mmap.mmap | None = None


def benchmark_now() -> float:
    """Read virtual monotonic time only under the explicit timewarp launcher."""
    global _TIMEWARP_CLOCK
    path = os.environ.get("PYPTO_TIMEWARP_CLOCK")
    if not path:
        return time.perf_counter()
    if _TIMEWARP_CLOCK is None:
        fd = os.open(path, os.O_RDONLY)
        try:
            _TIMEWARP_CLOCK = mmap.mmap(fd, _TIMEWARP_CLOCK_STRUCT.size, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
    while True:
        first, offset_ns = _TIMEWARP_CLOCK_STRUCT.unpack_from(_TIMEWARP_CLOCK)
        second, _ = _TIMEWARP_CLOCK_STRUCT.unpack_from(_TIMEWARP_CLOCK)
        if first == second and not first & 1:
            return (time.monotonic_ns() + offset_ns) / 1_000_000_000


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-temperature", type=float, default=0.0)
    parser.add_argument(
        "--traffic-evidence",
        type=Path,
        default=(
            Path(os.environ["PYPTO_TRAFFIC_EVIDENCE"])
            if os.environ.get("PYPTO_TRAFFIC_EVIDENCE")
            else None
        ),
        help="accepted exact traffic/scheduler evidence required by sleep and timewarp",
    )
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("pypto-serving arguments are required after --")
    if args.benchmark_temperature < 0:
        parser.error("--benchmark-temperature must be non-negative")
    return args, command


def _token_length_domain(case_id: str, field: str, value: Any) -> tuple[int, int]:
    minimum = 2 if field == "output_tokens" else 1
    if type(value) is int:
        low = high = value
    elif isinstance(value, dict):
        allowed = {"distribution", "min", "max"}
        if set(value) != allowed or value.get("distribution") != "uniform":
            raise ValueError(
                f"case {case_id} {field} must be an integer or an exact "
                "uniform distribution with distribution/min/max"
            )
        low = value.get("min")
        high = value.get("max")
        if type(low) is not int or type(high) is not int:
            raise ValueError(f"case {case_id} {field} uniform bounds must be integers")
    else:
        raise ValueError(f"case {case_id} has invalid {field}")
    if low < minimum or high < low:
        if field == "output_tokens":
            raise ValueError(
                f"case {case_id} needs at least two output tokens for TPOT with ordered bounds"
            )
        raise ValueError(f"case {case_id} input_tokens bounds must be positive and ordered")
    return low, high


def _explicit_request_shapes(case: dict[str, Any]) -> list[tuple[int, int]] | None:
    entries = case.get("request_shapes")
    if entries is None:
        return None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"case {case['id']} request_shapes must be a non-empty list")
    shapes: list[tuple[int, int]] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or not set(entry) <= {
            "input_tokens",
            "output_tokens",
            "repeat",
        }:
            raise ValueError(f"case {case['id']} request_shapes[{index}] has invalid fields")
        input_tokens = entry.get("input_tokens")
        output_tokens = entry.get("output_tokens")
        repeat = entry.get("repeat", 1)
        if type(input_tokens) is not int or input_tokens < 1:
            raise ValueError(
                f"case {case['id']} request_shapes[{index}] input_tokens must be positive"
            )
        if type(output_tokens) is not int or output_tokens < 2:
            raise ValueError(
                f"case {case['id']} request_shapes[{index}] output_tokens must be at least two"
            )
        if type(repeat) is not int or repeat < 1:
            raise ValueError(f"case {case['id']} request_shapes[{index}] repeat must be positive")
        shapes.extend([(input_tokens, output_tokens)] * repeat)
    if len(shapes) != case["requests"]:
        raise ValueError(
            f"case {case['id']} request_shapes expands to {len(shapes)} requests, "
            f"expected {case['requests']}"
        )
    return shapes


def sample_request_shapes(
    case: dict[str, Any], seed: int
) -> list[tuple[int, int]]:
    """Sample one reproducible input/output shape per logical request."""
    explicit = _explicit_request_shapes(case)
    if explicit is not None:
        return explicit
    input_low, input_high = _token_length_domain(
        str(case["id"]), "input_tokens", case["input_tokens"]
    )
    output_low, output_high = _token_length_domain(
        str(case["id"]), "output_tokens", case["output_tokens"]
    )
    rng = random.Random(seed)
    return [
        (rng.randint(input_low, input_high), rng.randint(output_low, output_high))
        for _ in range(int(case["requests"]))
    ]


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("benchmark manifest must use schema_version 1")
    if type(manifest.get("seed")) is not int:
        raise ValueError("benchmark seed must be an integer")
    for field in ("warmup_rounds", "measure_rounds"):
        value = manifest.get(field)
        if type(value) is not int or value < (1 if field == "measure_rounds" else 0):
            raise ValueError(f"{field} is invalid")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("benchmark manifest requires at least one case")
    ids: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError(f"invalid or duplicate case id: {case_id!r}")
        ids.add(case_id)
        for field in ("requests", "concurrency"):
            value = case.get(field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"case {case_id} has invalid {field}")
        explicit = _explicit_request_shapes(case)
        if explicit is None:
            _token_length_domain(case_id, "input_tokens", case.get("input_tokens"))
            _token_length_domain(case_id, "output_tokens", case.get("output_tokens"))
        elif "input_tokens" in case or "output_tokens" in case:
            raise ValueError(
                f"case {case_id} must use either request_shapes or input_tokens/output_tokens"
            )
        if case["concurrency"] > case["requests"]:
            raise ValueError(f"case {case_id} concurrency exceeds requests")
        arrival = case.get("arrival", {"mode": "wave"})
        if not isinstance(arrival, dict):
            raise ValueError(f"case {case_id} arrival must be an object")
        mode = arrival.get("mode", "wave")
        if mode not in {"serial", "wave", "fixed_qps", "poisson", "burst", "on_off", "trace"}:
            raise ValueError(f"case {case_id} has unsupported arrival mode {mode!r}")
        if mode == "serial" and case["concurrency"] != 1:
            raise ValueError(f"case {case_id} serial arrival requires concurrency=1")
        if mode in {"fixed_qps", "poisson", "on_off"}:
            qps = arrival.get("qps")
            if not isinstance(qps, (int, float)) or isinstance(qps, bool) or qps <= 0:
                raise ValueError(f"case {case_id} arrival qps must be positive")
        if mode == "burst":
            burst_size = arrival.get("burst_size")
            interval_ms = arrival.get("interval_ms")
            if type(burst_size) is not int or burst_size <= 0:
                raise ValueError(f"case {case_id} burst_size must be positive")
            if not isinstance(interval_ms, (int, float)) or isinstance(interval_ms, bool) or interval_ms < 0:
                raise ValueError(f"case {case_id} burst interval_ms must be non-negative")
        if mode == "on_off":
            for field in ("on_ms", "off_ms"):
                value = arrival.get(field)
                if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                    raise ValueError(f"case {case_id} arrival {field} must be positive")
        if mode == "trace":
            offsets = arrival.get("offsets_ms")
            if (
                not isinstance(offsets, list)
                or len(offsets) != case["requests"]
                or any(not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0 for value in offsets)
                or offsets != sorted(offsets)
            ):
                raise ValueError(
                    f"case {case_id} trace offsets_ms must be a sorted non-negative list matching requests"
                )
    return manifest


def arrival_offsets(case: dict[str, Any], seed: int) -> list[float] | None:
    """Return real-wall scheduling offsets; None preserves completion-driven waves."""
    arrival = case.get("arrival", {"mode": "wave"})
    mode = arrival.get("mode", "wave")
    count = int(case["requests"])
    if mode in {"serial", "wave"}:
        return None
    if mode == "fixed_qps":
        interval = 1.0 / float(arrival["qps"])
        return [index * interval for index in range(count)]
    if mode == "poisson":
        rng = random.Random(seed)
        offsets: list[float] = []
        current = 0.0
        for index in range(count):
            if index:
                current += rng.expovariate(float(arrival["qps"]))
            offsets.append(current)
        return offsets
    if mode == "burst":
        burst_size = int(arrival["burst_size"])
        interval = float(arrival["interval_ms"]) / 1000.0
        return [(index // burst_size) * interval for index in range(count)]
    if mode == "on_off":
        spacing = 1.0 / float(arrival["qps"])
        on_seconds = float(arrival["on_ms"]) / 1000.0
        off_seconds = float(arrival["off_ms"]) / 1000.0
        offsets = []
        current = 0.0
        window_start = 0.0
        for _ in range(count):
            if current + 1e-12 >= window_start + on_seconds:
                window_start += on_seconds + off_seconds
                current = window_start
            offsets.append(current)
            current += spacing
        return offsets
    if mode == "trace":
        return [float(value) / 1000.0 for value in arrival["offsets_ms"]]
    raise AssertionError(f"validated arrival mode became unsupported: {mode}")


def _round_seed(manifest_seed: int, case_id: str, phase: str, round_index: int) -> int:
    return (
        manifest_seed
        + round_index * 100_003
        + sum(ord(char) for char in case_id)
        + (0 if phase == "warmup" else 1_000_003)
    )


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def build_workload_contract(
    manifest: dict[str, Any], manifest_sha256: str
) -> dict[str, Any]:
    """Expand all random shapes and arrivals into a deterministic traffic identity."""
    cases: list[dict[str, Any]] = []
    for case_index, case in enumerate(manifest["cases"]):
        case_id = str(case["id"])
        case_seed = int(manifest["seed"]) + case_index * 1_000_003
        shapes = sample_request_shapes(case, case_seed)
        rounds: list[dict[str, Any]] = []
        for phase, count in (
            ("warmup", int(manifest["warmup_rounds"])),
            ("measure", int(manifest["measure_rounds"])),
        ):
            for round_index in range(1, count + 1):
                seed = _round_seed(int(manifest["seed"]), case_id, phase, round_index)
                offsets = arrival_offsets(case, seed)
                rounds.append(
                    {
                        "phase": phase,
                        "round": round_index,
                        "arrival_seed": seed,
                        "arrival_offsets_ms": (
                            None if offsets is None else [offset * 1000.0 for offset in offsets]
                        ),
                    }
                )
        cases.append(
            {
                "id": case_id,
                "concurrency": int(case["concurrency"]),
                "arrival": case.get("arrival", {"mode": "wave"}),
                "request_shapes": [
                    {
                        "request_index": index,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                    for index, (input_tokens, output_tokens) in enumerate(shapes, start=1)
                ],
                "rounds": rounds,
            }
        )
    contract = {
        "schema_version": 1,
        "kind": "pypto_workload_contract",
        "manifest_sha256": manifest_sha256,
        "seed": int(manifest["seed"]),
        "warmup_rounds": int(manifest["warmup_rounds"]),
        "measure_rounds": int(manifest["measure_rounds"]),
        "cases": cases,
        "simulation_eligible": False,
        "evidence_requirement": {
            "minimum_independent_native_runs": 3,
            "minimum_workloads_per_scheduler_feature": 3,
            "exact_contract_only": True,
        },
    }
    contract["workload_contract_sha256"] = _canonical_sha256(contract)
    return contract


def validate_traffic_evidence(
    contract: dict[str, Any], evidence: dict[str, Any]
) -> None:
    if evidence.get("schema_version") != 1 or evidence.get("kind") != "pypto_traffic_evidence":
        raise ValueError("traffic evidence must be a schema-v1 pypto_traffic_evidence object")
    if evidence.get("status") != "accepted" or evidence.get("evidence_eligible") is not True:
        raise ValueError("traffic evidence is not accepted and evidence-eligible")
    for field in ("workload_contract_sha256", "manifest_sha256"):
        if evidence.get(field) != contract.get(field):
            raise ValueError(f"traffic evidence {field} does not match the workload contract")
    native_runs = evidence.get("native_runs")
    if not isinstance(native_runs, list) or len(native_runs) < 3:
        raise ValueError("traffic evidence requires at least three independent native runs")
    run_ids: set[str] = set()
    workload_hashes: set[str] = set()
    for run in native_runs:
        if not isinstance(run, dict):
            raise ValueError("traffic evidence native_runs entries must be objects")
        run_id = run.get("id")
        workload_hash = run.get("workload_sha256")
        if not isinstance(run_id, str) or not run_id or run_id in run_ids:
            raise ValueError("traffic evidence native run IDs must be unique non-empty strings")
        if (
            not isinstance(workload_hash, str)
            or len(workload_hash) != 64
            or workload_hash in workload_hashes
        ):
            raise ValueError("traffic evidence native workload hashes must be unique SHA256 values")
        if run.get("lease_clean") is not True or run.get("exact_completion") is not True:
            raise ValueError(f"traffic evidence native run {run_id} is not clean and exact")
        run_ids.add(run_id)
        workload_hashes.add(workload_hash)
    features = evidence.get("scheduler_features")
    if not isinstance(features, list) or not features:
        raise ValueError("traffic evidence requires exact scheduler_features")
    identities: set[str] = set()
    for feature in features:
        if not isinstance(feature, dict) or not isinstance(feature.get("feature"), dict):
            raise ValueError("traffic evidence scheduler feature entries are invalid")
        identity = _canonical_sha256(feature["feature"])
        if identity in identities:
            raise ValueError("traffic evidence contains duplicate scheduler feature identities")
        source_run_ids = feature.get("source_run_ids")
        if (
            not isinstance(source_run_ids, list)
            or len(set(source_run_ids)) < 3
            or not set(source_run_ids) <= run_ids
        ):
            raise ValueError(
                "each scheduler feature requires at least three independent source native runs"
            )
        identities.add(identity)
    if evidence.get("allow_extrapolation") is not False:
        raise ValueError("traffic evidence must explicitly disable extrapolation")


def _simulation_mode() -> str | None:
    if os.environ.get("PYPTO_TIMEWARP_PLAN"):
        return "timewarp"
    if os.environ.get("PYPTO_NATIVE_DELAY_PLAN") or os.environ.get("PYPTO_SLEEP_PLAN"):
        return "sleep"
    return None


def _install_native_graph_timing(path: Path) -> None:
    """Optionally record native L3 wall time without changing execution."""
    from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin

    records: list[dict[str, Any]] = []
    original_run_l3 = L3DispatchMixin._run_l3

    def flush_records() -> None:
        if not records:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="ascii") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        records.clear()

    def run_l3(self, callable_spec, *args, config=None):
        started = time.perf_counter_ns()
        try:
            return original_run_l3(self, callable_spec, *args, config=config)
        finally:
            records.append(
                {
                    "event": "native_graph_wall",
                    "program": str(callable_spec.name),
                    "wall_us": (time.perf_counter_ns() - started) / 1000.0,
                }
            )

    atexit.register(flush_records)
    L3DispatchMixin._run_l3 = run_l3


def build_prompt(tokenizer: Any, target: int, seed: int) -> str:
    words = tuple(word for word in WORDS if len(tokenizer.encode(word)) == 1)
    if not words:
        raise ValueError("tokenizer has no known single-token benchmark words")
    rng = random.Random(seed)
    for _ in range(128):
        prompt = "".join(rng.choice(words) for _ in range(target))
        if len(tokenizer.encode(prompt)) == target:
            return prompt
    raise ValueError(f"could not construct an exact {target}-token prompt")


async def consume_request(
    engine: Any,
    prompt: str,
    config: Any,
    request_id: str,
    ready: asyncio.Event,
) -> dict[str, Any]:
    await ready.wait()
    started = benchmark_now()
    token_times: list[float] = []
    token_ids: list[int] = []
    completion_tokens = 0
    finish_reason: str | None = None
    terminal = None
    outputs = engine.add_request(request_id, prompt, config)
    async with contextlib.aclosing(outputs):
        async for output in outputs:
            now = benchmark_now()
            observed = int(output.completion_tokens)
            if observed > completion_tokens:
                token_times.extend([now] * (observed - completion_tokens))
                completion_tokens = observed
            if output.token_ids:
                token_ids = [int(token) for token in output.token_ids]
            if output.finished:
                terminal = now
                finish_reason = engine.normalize_finish_reason(output.finish_reason)
    if terminal is None or not token_times:
        raise RuntimeError(f"request {request_id} produced no complete token stream")
    if completion_tokens != config.max_new_tokens or finish_reason != "length":
        raise RuntimeError(
            f"request {request_id} ended with tokens={completion_tokens}, reason={finish_reason}"
        )
    ttft = token_times[0] - started
    e2el = terminal - started
    tpot = (token_times[-1] - token_times[0]) / (completion_tokens - 1)
    return {
        "request_id": request_id,
        "ttft_ms": ttft * 1000.0,
        "tpot_ms": tpot * 1000.0,
        "e2el_ms": e2el * 1000.0,
        "token_event_ms": [(stamp - started) * 1000.0 for stamp in token_times],
        "token_ids": token_ids,
        "token_count": completion_tokens,
        "finish_reason": finish_reason,
    }


async def run_case_round(
    engine: Any,
    case: dict[str, Any],
    requests: list[tuple[str, int, int]],
    config: Any,
    phase: str,
    round_index: int,
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    offsets = arrival_offsets(case, seed)
    round_started = benchmark_now()

    async def run_request(
        prompt: str, input_tokens: int, output_tokens: int, request_id: str, ready: asyncio.Event
    ) -> dict[str, Any]:
        request_started = benchmark_now()
        row = await consume_request(
            engine,
            prompt,
            replace(config, max_new_tokens=output_tokens),
            request_id,
            ready,
        )
        request_completed = benchmark_now()
        row.update(
            {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "request_started_offset_ms": (request_started - round_started) * 1000.0,
                "request_completed_offset_ms": (request_completed - round_started) * 1000.0,
            }
        )
        return row

    if offsets is None:
        rows: list[dict[str, Any]] = []
        concurrency = int(case["concurrency"])
        for wave_start in range(0, len(requests), concurrency):
            wave = requests[wave_start : wave_start + concurrency]
            ready = asyncio.Event()
            tasks = []
            for offset, (prompt, input_tokens, output_tokens) in enumerate(
                wave, start=wave_start
            ):
                request_id = f"bench-{phase}-{case['id']}-r{round_index}-q{offset + 1}"
                tasks.append(
                    asyncio.create_task(
                        run_request(
                            prompt, input_tokens, output_tokens, request_id, ready
                        )
                    )
                )
            await asyncio.sleep(0)
            ready.set()
            rows.extend(await asyncio.gather(*tasks))
        return rows

    semaphore = asyncio.Semaphore(int(case["concurrency"]))
    real_start = time.monotonic()

    async def scheduled_request(
        index: int, request_shape: tuple[str, int, int], offset: float
    ) -> dict[str, Any]:
        prompt, input_tokens, output_tokens = request_shape
        delay = real_start + offset - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        arrived = benchmark_now()
        async with semaphore:
            admitted = benchmark_now()
            ready = asyncio.Event()
            ready.set()
            request_id = f"bench-{phase}-{case['id']}-r{round_index}-q{index + 1}"
            row = await run_request(
                prompt, input_tokens, output_tokens, request_id, ready
            )
        row.update(
            {
                "arrival_mode": case["arrival"]["mode"],
                "scheduled_offset_ms": offset * 1000.0,
                "client_queue_ms": (admitted - arrived) * 1000.0,
            }
        )
        return row

    return await asyncio.gather(
        *(
            asyncio.create_task(scheduled_request(index, request_shape, offsets[index]))
            for index, request_shape in enumerate(requests)
        )
    )


def row_with_context(
    row: dict[str, Any], case: dict[str, Any], phase: str, round_index: int, request_index: int
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "phase": phase,
        "case": case["id"],
        "round": round_index,
        "request_index": request_index,
        "concurrency": case["concurrency"],
        **row,
    }


def main() -> int:
    args, command = parse_args()
    output = args.output.resolve()
    if output.exists():
        print(f"error: refusing existing output: {output}", file=sys.stderr)
        return 2
    manifest_path = args.manifest.resolve()
    try:
        manifest = load_manifest(manifest_path)
        manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        workload_contract = build_workload_contract(manifest, manifest_sha256)
        simulation_mode = _simulation_mode()
        if simulation_mode is not None and args.traffic_evidence is None:
            raise ValueError(
                f"{simulation_mode} requires --traffic-evidence for this exact workload contract"
            )
        if args.traffic_evidence is not None:
            evidence = json.loads(args.traffic_evidence.resolve().read_text(encoding="utf-8"))
            validate_traffic_evidence(workload_contract, evidence)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: invalid benchmark manifest or traffic evidence: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)

    from pypto_serving.cli import main as cli

    native_graph_timing = os.environ.get("PYPTO_NATIVE_GRAPH_TIMING", "").strip()
    if native_graph_timing:
        _install_native_graph_timing(Path(native_graph_timing).resolve())

    async def generate_manifest(engine: Any, _prompts: list[str], base_config: Any) -> int:
        request_sets: dict[str, list[tuple[str, int, int]]] = {}
        for case_index, case in enumerate(manifest["cases"]):
            case_seed = int(manifest["seed"]) + case_index * 1_000_003
            shapes = sample_request_shapes(case, case_seed)
            request_sets[case["id"]] = [
                (
                    build_prompt(
                        engine.tokenizer,
                        input_tokens,
                        case_seed + request_index,
                    ),
                    input_tokens,
                    output_tokens,
                )
                for request_index, (input_tokens, output_tokens) in enumerate(shapes)
            ]
        metadata = {
            "schema_version": 1,
            "manifest_sha256": manifest_sha256,
            "workload_contract_sha256": workload_contract["workload_contract_sha256"],
            "workload_contract": workload_contract,
            "prompt_sha256": {
                case_id: [hashlib.sha256(prompt.encode()).hexdigest() for prompt, _, _ in requests]
                for case_id, requests in request_sets.items()
            },
            "requests": {
                case_id: [
                    {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    }
                    for prompt, input_tokens, output_tokens in requests
                ]
                for case_id, requests in request_sets.items()
            },
        }
        output.with_suffix(output.suffix + ".meta.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        total = 0
        with output.open("x", encoding="utf-8") as stream:
            phases = (
                ("warmup", int(manifest["warmup_rounds"])),
                ("measure", int(manifest["measure_rounds"])),
            )
            for phase, rounds in phases:
                for case in manifest["cases"]:
                    config = replace(
                        base_config,
                        stream=True,
                        temperature=args.benchmark_temperature,
                        top_p=base_config.top_p,
                        ignore_eos=True,
                    )
                    for round_index in range(1, rounds + 1):
                        rows = await run_case_round(
                            engine,
                            case,
                            request_sets[case["id"]],
                            config,
                            phase,
                            round_index,
                            seed=_round_seed(
                                int(manifest["seed"]),
                                str(case["id"]),
                                phase,
                                round_index,
                            ),
                        )
                        for request_index, row in enumerate(rows, start=1):
                            record = row_with_context(
                                row, case, phase, round_index, request_index
                            )
                            stream.write(json.dumps(record, sort_keys=True) + "\n")
                            total += int(record["token_count"])
                        stream.flush()
                        print(
                            f"[stream-benchmark {phase}] case={case['id']} "
                            f"round={round_index} requests={len(rows)}",
                            flush=True,
                        )
        return total

    cli._generate_prompts = generate_manifest
    sys.argv = ["pypto-serving", *command]
    cli.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
