from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_static_reachability.py"


def _load():
    spec = importlib.util.spec_from_file_location("static_reachability", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_generated_predicates_prove_every_mixed_child_inactive(tmp_path: Path) -> None:
    module = _load()
    plan = tmp_path / "plan.json"
    source = tmp_path / "model.cpp"
    plan.write_text(
        json.dumps(
            {
                "kernel_models": [
                    {"program": "model_fwd", "func_id": value, "fail_closed": True}
                    for value in (0, 3, 4, 9)
                ]
            }
        ),
        encoding="utf-8",
    )
    source.write_text(
        """void entry() {
    if ((4 < static_cast<int64_t>(max_count))) {
        rt_submit_aiv_task(0, params);
    }
    int64_t rows_inline100 = (int64_t)normalized.shapes[0];
    if ((2048 <= rows_inline100)) {
        MixedKernels mixed_1 = {3, 4, 4};
        rt_submit_task(mixed_1, params);
    } else {
        if (((rows_inline100 % 64) == 0)) {
            rt_submit_aic_task(9, params);
        }
    }
}
""",
        encoding="ascii",
    )

    report = module.build_report(
        plan, source, "model_fwd", {"max_count": 1}, row_extent=16
    )

    assert report["strict_ready"] is True
    assert report["proven_inactive_callable_ids"] == [
        "model_fwd:0",
        "model_fwd:3",
        "model_fwd:4",
        "model_fwd:9",
    ]
    assert report["capture_absence_used_as_proof"] is False
    assert report["contract"]["row_derivations"]["rows_inline100"]["tensor"] == "normalized"


def test_multi_extent_proof_requires_every_supported_extent(tmp_path: Path) -> None:
    module = _load()
    plan = tmp_path / "plan.json"
    source = tmp_path / "model.cpp"
    plan.write_text(
        json.dumps(
            {
                "kernel_models": [
                    {"program": "model_fwd", "func_id": 3, "fail_closed": True},
                    {"program": "model_fwd", "func_id": 4, "fail_closed": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    source.write_text(
        """void entry() {
    int64_t rows_inline100 = (int64_t)hidden.shapes[0];
    if ((2048 <= rows_inline100)) {
        rt_submit_aiv_task(3, params);
    }
    int64_t rows_inline200 = (int64_t)selected_hidden.shapes[0];
    if ((32 <= rows_inline200)) {
        rt_submit_aiv_task(4, params);
    }
}
""",
        encoding="ascii",
    )

    report = module.build_multi_extent_report(
        plan,
        source,
        "model_fwd",
        {"rows_inline200": 16},
        row_extents=[16, 64, 4096],
    )

    assert report["strict_ready"] is False
    assert report["reachable_callable_ids"] == ["model_fwd:3"]
    assert report["proven_inactive_callable_ids"] == ["model_fwd:4"]
    assert report["contract"]["row_extents"] == [16, 64, 4096]


def test_reachable_or_unknown_site_is_not_proven(tmp_path: Path) -> None:
    module = _load()
    plan = tmp_path / "plan.json"
    source = tmp_path / "model.cpp"
    plan.write_text(
        json.dumps(
            {
                "kernel_models": [
                    {"program": "model_fwd", "func_id": 1, "fail_closed": True},
                    {"program": "model_fwd", "func_id": 2, "fail_closed": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    source.write_text(
        """void entry() {
    if ((0 < rows_inline100)) {
        rt_submit_aiv_task(1, params);
    }
    if ((0 < unknown_blocks)) {
        rt_submit_aiv_task(2, params);
    }
}
""",
        encoding="ascii",
    )

    report = module.build_report(
        plan, source, "model_fwd", {"rows_inline100": 16}, row_extent=None
    )

    assert report["strict_ready"] is False
    assert report["reachable_callable_ids"] == ["model_fwd:1"]
    assert report["unresolved_callable_ids"] == ["model_fwd:2"]
