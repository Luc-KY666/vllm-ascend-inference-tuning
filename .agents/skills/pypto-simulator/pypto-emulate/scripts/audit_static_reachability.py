#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ReachabilityError(ValueError):
    pass


@dataclass(frozen=True)
class BranchCondition:
    expression: str
    expected: bool
    line: int


@dataclass(frozen=True)
class SubmitSite:
    line: int
    conditions: tuple[BranchCondition, ...]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prove fail-closed compiled children unreachable from generated orchestration"
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--orchestration-source", type=Path, required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument(
        "--symbol",
        action="append",
        default=[],
        metavar="NAME=INTEGER",
        help="bind a generated scalar to a fixed supported-contract value",
    )
    parser.add_argument(
        "--row-extent",
        type=int,
        action="append",
        help=(
            "bind generated rows_inline* variables assigned from tensor.shapes[0] to an "
            "exact allocated-row extent; repeat for every supported extent"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_symbols(values: list[str]) -> dict[str, int]:
    symbols: dict[str, int] = {}
    for value in values:
        name, separator, raw = value.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ReachabilityError("--symbol must use NAME=INTEGER")
        try:
            parsed = int(raw)
        except ValueError as error:
            raise ReachabilityError("--symbol must use NAME=INTEGER") from error
        if name in symbols and symbols[name] != parsed:
            raise ReachabilityError(f"conflicting symbol binding: {name}")
        symbols[name] = parsed
    return symbols


def _condition_from_line(
    text: str,
    last_closed: tuple[BranchCondition, ...] | None,
    line: int,
) -> tuple[BranchCondition, ...] | None:
    match = re.fullmatch(r"if \((.*)\) \{", text)
    if match:
        return (BranchCondition(match.group(1), True, line),)
    match = re.fullmatch(r"else if \((.*)\) \{", text)
    if match:
        if not last_closed:
            raise ReachabilityError(f"else-if without a preceding branch at line {line}")
        previous = last_closed[-1]
        return (
            BranchCondition(previous.expression, not previous.expected, previous.line),
            BranchCondition(match.group(1), True, line),
        )
    if text == "else {":
        if not last_closed:
            raise ReachabilityError(f"else without a preceding branch at line {line}")
        previous = last_closed[-1]
        return (BranchCondition(previous.expression, not previous.expected, previous.line),)
    return None


def _parse_orchestration(
    source: str,
) -> tuple[dict[int, list[SubmitSite]], dict[str, dict[str, Any]]]:
    scopes: list[tuple[BranchCondition, ...]] = []
    mixed: dict[str, tuple[int, ...]] = {}
    sites: dict[int, list[SubmitSite]] = {}
    row_derivations: dict[str, dict[str, Any]] = {}
    last_closed: tuple[BranchCondition, ...] | None = None

    for line_number, raw_line in enumerate(source.splitlines(), 1):
        text = raw_line.strip()
        while text.startswith("}"):
            last_closed = scopes.pop() if scopes else None
            text = text[1:].lstrip()
            if text.startswith(";"):
                text = text[1:].lstrip()

        branch = _condition_from_line(text, last_closed, line_number)
        if branch is not None:
            scopes.append(branch)
        elif text.endswith("{"):
            scopes.append(())

        match = re.fullmatch(
            r"MixedKernels\s+(mixed_\d+)\s*=\s*\{([^}]*)\};", text
        )
        if match:
            children = tuple(dict.fromkeys(int(value) for value in match.group(2).split(",")))
            mixed[match.group(1)] = children

        match = re.search(r"rt_submit_(?:aiv_|aic_)?task\(([^,]+),", text)
        if match:
            target = match.group(1).strip()
            if target in mixed:
                children = mixed[target]
            elif target.isdigit():
                children = (int(target),)
            else:
                raise ReachabilityError(
                    f"unrecognized submit target {target!r} at line {line_number}"
                )
            conditions = tuple(condition for scope in scopes for condition in scope)
            site = SubmitSite(line=line_number, conditions=conditions)
            for child in children:
                sites.setdefault(child, []).append(site)

        match = re.fullmatch(
            r"int64_t\s+(rows_inline\d+)\s*=\s*\(int64_t\)"
            r"([A-Za-z_]\w*)\.shapes\[0\];",
            text,
        )
        if match:
            row_derivations[match.group(1)] = {
                "tensor": match.group(2),
                "source_line": line_number,
                "source_expression": text,
            }

    return sites, row_derivations


def _normalize_expression(expression: str) -> str:
    normalized = re.sub(
        r"static_cast<int64_t>\(([A-Za-z_]\w*)\)", r"\1", expression
    )
    normalized = normalized.replace("&&", " and ").replace("||", " or ")
    normalized = re.sub(r"(?<![=!<>])!(?!=)", " not ", normalized)
    return normalized.strip()


_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.BinOp,
    ast.Mod,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Name,
    ast.Load,
    ast.Constant,
)


def _evaluate(expression: str, symbols: dict[str, int]) -> bool | None:
    try:
        tree = ast.parse(_normalize_expression(expression), mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
        if isinstance(node, ast.Name) and node.id not in symbols:
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (bool, int)):
            return None
    return bool(eval(compile(tree, "<reachability>", "eval"), {"__builtins__": {}}, symbols))


def build_report(
    plan_path: Path,
    orchestration_path: Path,
    program: str,
    explicit_symbols: dict[str, int],
    row_extent: int | None,
) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    source = orchestration_path.read_text(encoding="utf-8")
    sites, row_derivations = _parse_orchestration(source)
    symbols = dict(explicit_symbols)
    if row_extent is not None:
        if row_extent <= 0:
            raise ReachabilityError("--row-extent must be positive")
        for name in row_derivations:
            symbols.setdefault(name, row_extent)

    targets = sorted(
        int(entry["func_id"])
        for entry in plan.get("kernel_models", [])
        if str(entry.get("program")) == program and entry.get("fail_closed")
    )
    if not targets:
        raise ReachabilityError(f"plan has no fail-closed children for program {program!r}")

    results = []
    proven = []
    unresolved = []
    reachable = []
    for func_id in targets:
        child_sites = sites.get(func_id, [])
        site_results = []
        child_proven = True
        child_reachable = False
        for site in child_sites:
            evaluated = []
            false_conditions = []
            unknown_conditions = []
            for condition in site.conditions:
                value = _evaluate(condition.expression, symbols)
                item = {
                    "expression": condition.expression,
                    "expected": condition.expected,
                    "value": value,
                    "source_line": condition.line,
                }
                evaluated.append(item)
                if value is None:
                    unknown_conditions.append(item)
                elif value != condition.expected:
                    false_conditions.append(item)
            if false_conditions:
                status = "proven_unreachable"
            elif unknown_conditions:
                status = "unresolved"
                child_proven = False
            else:
                status = "reachable"
                child_proven = False
                child_reachable = True
            site_results.append(
                {
                    "source_line": site.line,
                    "status": status,
                    "conditions": evaluated,
                    "contradictions": false_conditions,
                }
            )

        if not child_sites:
            status = "proven_unreachable_no_submit_reference"
        elif child_proven:
            status = "proven_unreachable"
        elif child_reachable:
            status = "reachable"
        else:
            status = "unresolved"
        callable_id = f"{program}:{func_id}"
        if status.startswith("proven_unreachable"):
            proven.append(callable_id)
        elif status == "reachable":
            reachable.append(callable_id)
        else:
            unresolved.append(callable_id)
        results.append(
            {
                "callable_id": callable_id,
                "func_id": func_id,
                "status": status,
                "submit_sites": site_results,
            }
        )

    used_row_symbols = sorted(
        name
        for name in row_derivations
        if any(re.search(rf"\b{re.escape(name)}\b", condition.expression)
               for func_id in targets
               for site in sites.get(func_id, [])
               for condition in site.conditions)
    )
    return {
        "schema_version": 1,
        "producer": "pypto-static-reachability-audit",
        "program": program,
        "source_plan": {"path": str(plan_path.resolve()), "sha256": _sha256(plan_path)},
        "orchestration_source": {
            "path": str(orchestration_path.resolve()),
            "sha256": _sha256(orchestration_path),
        },
        "contract": {
            "explicit_symbols": dict(sorted(explicit_symbols.items())),
            "row_extent": row_extent,
            "symbols": dict(sorted(symbols.items())),
            "row_derivations": {
                name: row_derivations[name] for name in used_row_symbols
            },
        },
        "target_callable_ids": [f"{program}:{func_id}" for func_id in targets],
        "proven_inactive_callable_ids": proven,
        "unresolved_callable_ids": unresolved,
        "reachable_callable_ids": reachable,
        "callable_results": results,
        "strict_ready": len(proven) == len(targets),
        "evidence_kind": "generated_orchestration_static_predicate_proof",
        "capture_absence_used_as_proof": False,
    }


def build_multi_extent_report(
    plan_path: Path,
    orchestration_path: Path,
    program: str,
    explicit_symbols: dict[str, int],
    row_extents: list[int],
) -> dict[str, Any]:
    if not row_extents:
        raise ReachabilityError("at least one row extent is required")
    if len(set(row_extents)) != len(row_extents):
        raise ReachabilityError("duplicate --row-extent values are not allowed")
    scenarios = [
        build_report(
            plan_path,
            orchestration_path,
            program,
            explicit_symbols,
            row_extent,
        )
        for row_extent in sorted(row_extents)
    ]
    targets = scenarios[0]["target_callable_ids"]
    if any(scenario["target_callable_ids"] != targets for scenario in scenarios[1:]):
        raise ReachabilityError("row-extent scenarios disagree on target callables")

    results = []
    proven = []
    reachable = []
    unresolved = []
    for callable_id in targets:
        scenario_results = []
        statuses = []
        for scenario in scenarios:
            result = next(
                item
                for item in scenario["callable_results"]
                if item["callable_id"] == callable_id
            )
            statuses.append(result["status"])
            scenario_results.append(
                {
                    "row_extent": scenario["contract"]["row_extent"],
                    "status": result["status"],
                    "submit_sites": result["submit_sites"],
                }
            )
        if all(status.startswith("proven_unreachable") for status in statuses):
            status = "proven_unreachable_all_row_extents"
            proven.append(callable_id)
        elif "reachable" in statuses:
            status = "reachable"
            reachable.append(callable_id)
        else:
            status = "unresolved"
            unresolved.append(callable_id)
        results.append(
            {
                "callable_id": callable_id,
                "func_id": int(callable_id.rsplit(":", 1)[1]),
                "status": status,
                "row_extent_scenarios": scenario_results,
            }
        )

    first = scenarios[0]
    return {
        "schema_version": 1,
        "producer": "pypto-static-reachability-audit",
        "program": program,
        "source_plan": first["source_plan"],
        "orchestration_source": first["orchestration_source"],
        "contract": {
            "explicit_symbols": dict(sorted(explicit_symbols.items())),
            "row_extent": None,
            "row_extents": sorted(row_extents),
            "scenario_contracts": [scenario["contract"] for scenario in scenarios],
        },
        "target_callable_ids": targets,
        "proven_inactive_callable_ids": proven,
        "unresolved_callable_ids": unresolved,
        "reachable_callable_ids": reachable,
        "callable_results": results,
        "strict_ready": len(proven) == len(targets),
        "evidence_kind": "generated_orchestration_static_predicate_proof",
        "capture_absence_used_as_proof": False,
    }


def main() -> int:
    args = _parse_args()
    try:
        row_extents = args.row_extent or []
        if len(row_extents) > 1:
            report = build_multi_extent_report(
                args.plan.resolve(),
                args.orchestration_source.resolve(),
                args.program,
                _parse_symbols(args.symbol),
                row_extents,
            )
        else:
            report = build_report(
                args.plan.resolve(),
                args.orchestration_source.resolve(),
                args.program,
                _parse_symbols(args.symbol),
                row_extents[0] if row_extents else None,
            )
    except (OSError, ValueError, ReachabilityError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"proved {len(report['proven_inactive_callable_ids'])}/"
        f"{len(report['target_callable_ids'])} inactive callables"
    )
    return 0 if report["strict_ready"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
