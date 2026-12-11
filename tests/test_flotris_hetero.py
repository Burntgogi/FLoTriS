"""Unit tests for v0.4.0 heterogeneous cross-model oracle verification (`flotris_hetero`)."""

from __future__ import annotations

import json
from pathlib import Path

from fn_adapter.bench_realistic import PUBLIC, RealisticTask
from fn_adapter.flotris_hetero import (
    build_oracle_bundle,
    export_public_only_specs,
    load_oracle_bundle,
    sanitize_external_oracle_source,
    summarize_hetero_results,
)


def _sample_task() -> RealisticTask:
    return RealisticTask(
        task_id="co_demo",
        family="co_demo",
        prompt="Fix co_demo",
        files={
            "docs/spec.md": "# Demo\nReturn x + 1\n",
            "src/core.py": "def inc(x):\n    return x\n",
            "src/api.py": "from core import inc\ndef evaluate(x):\n    return inc(x)\n",
            PUBLIC: "from api import evaluate\ndef test_pub():\n    assert evaluate(1) == 2\n",
        },
        hidden_test="SECRET_HIDDEN_ASSERT = 999\ndef test_hid():\n    assert True\n",
        reference_edits={"src/core.py": "def inc(x):\n    return x + 1  # SECRET_REF\n"},
        public_test_count=1,
        hidden_test_count=1,
    )


def test_export_public_only_specs_physically_strips_hidden_and_reference():
    specs = export_public_only_specs([_sample_task()])
    blob = json.dumps(specs)
    assert len(specs) == 1
    assert specs[0]["task_id"] == "co_demo"
    assert "docs/spec.md" in specs[0]["files"]
    assert PUBLIC in specs[0]["files"]
    assert "SECRET_HIDDEN_ASSERT" not in blob
    assert "SECRET_REF" not in blob
    assert "hidden_test" not in specs[0]
    assert "reference_edits" not in specs[0]


def test_sanitize_external_oracle_blocks_core_imports_and_dangerous_calls():
    code = """
from api import evaluate

def test_inv_clean():
    assert evaluate(2) == 3

def test_bad_core():
    from core import inc
    assert inc(1) == 2

def test_bad_os():
    import os
    assert os.getcwd()

def test_bad_eval():
    assert eval("1+1") == 2
"""
    acc, rej = sanitize_external_oracle_source(code)
    assert [n for n, _ in acc] == ["test_inv_clean"]
    reasons = {r["name"]: r["reason"] for r in rej}
    assert reasons["test_bad_core"] == "forbidden_import:core"
    assert reasons["test_bad_os"] == "forbidden_import:os"
    assert reasons["test_bad_eval"] == "forbidden_call:eval"


def test_oracle_bundle_roundtrip_and_summary_false_alarm_diagnostics(tmp_path: Path):
    bundle = build_oracle_bundle(
        suite="cross_oracle12",
        oracle_author="independent_test",
        oracles_by_task={
            "co_demo": "from api import evaluate\ndef test_inv_1():\n    assert evaluate(0) == 1\n",
        },
    )
    assert bundle["task_count"] == 1
    assert bundle["total_oracle_tests"] == 1
    p = tmp_path / "bundle.json"
    p.write_text(json.dumps(bundle), encoding="utf-8")
    loaded = load_oracle_bundle(p)
    assert list(loaded.keys()) == ["co_demo"]
    assert len(loaded["co_demo"]) == 1

    summary = summarize_hetero_results(
        [
            {
                "task_id": "t1",
                "anchor_hidden_passed": True,
                "hetero_hidden_passed": True,
                "escalated": False,
                "chosen": "A_anchor",
                "attempts": [{"strict_public_ok": True, "wall_s": 50.0}],
                "ledger": {"wall_s": 51.0},
                "self_oracle_control": {"would_escalate": True},
            },
            {
                "task_id": "t2",
                "anchor_hidden_passed": False,
                "hetero_hidden_passed": True,
                "escalated": True,
                "chosen": "Plan_B",
                "attempts": [{"strict_public_ok": False, "wall_s": 60.0}],
                "ledger": {"wall_s": 130.0},
                "self_oracle_control": {"would_escalate": True},
            },
            {
                "task_id": "t3",
                "anchor_hidden_passed": True,
                "hetero_hidden_passed": True,
                "escalated": True,
                "chosen": "A_anchor",
                "attempts": [{"strict_public_ok": False, "wall_s": 40.0}],
                "ledger": {"wall_s": 100.0},
                "self_oracle_control": {"would_escalate": True},
            },
        ]
    )
    assert summary["anchor_strict_hidden_passed"] == 1
    assert summary["anchor_salvage_hidden_passed"] == 2
    assert summary["hetero_hidden_passed"] == 3
    assert summary["paired_table"]["b_rescues"] == 1
    assert summary["paired_table"]["c_reversals"] == 0
    assert summary["oracle_diagnostics"]["escalated_count"] == 2
    assert summary["oracle_diagnostics"]["false_alarm_escalations"] == 1
    assert summary["oracle_diagnostics"]["true_fail_recall"] == 1.0
    assert summary["self_oracle_control_diagnostics"]["false_alarm_escalations"] == 2
    assert summary["verdict"] == "HETERO_POSITIVE_ZERO_REVERSAL"
