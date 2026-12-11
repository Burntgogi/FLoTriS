"""Unit tests for v0.4.0 heterogeneous cross-model oracle verification (`flotris_hetero`)."""

from __future__ import annotations

import json
from pathlib import Path

from fn_adapter.bench_cross_oracle12 import CROSS_ORACLE12_TASKS
from fn_adapter.bench_heldout50 import HARD16_IDS, load_heldout50_tasks
from fn_adapter.bench_realistic import PUBLIC, RealisticTask
from fn_adapter.flotris_core import Ledger
from fn_adapter.flotris_hetero import (
    build_oracle_bundle,
    export_public_only_specs,
    load_oracle_bundle,
    main as hetero_main,
    sanitize_external_oracle_source,
    summarize_hetero_results,
    synthesize_heterogeneous_oracle_via_http,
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


def test_synthesize_heterogeneous_oracle_via_http_blind_and_sanitized(monkeypatch):
    captured: dict = {}

    def _fake_post(*, base_url, api_key, body, timeout_s=180.0, caps=None, headers=None, usage_sink=None):
        captured["base_url"] = base_url
        captured["body"] = body
        captured["api_key"] = api_key
        if usage_sink is not None:
            usage_sink["prompt_tokens"] = 321
            usage_sink["completion_tokens"] = 123
            usage_sink["total_tokens"] = 444
            usage_sink["llm_calls"] = 1
        return (
            "```python\n"
            "from api import evaluate\n\n"
            "def test_inv_safe():\n"
            "    assert evaluate(5) == 6\n\n"
            "def test_bad_private():\n"
            "    from core import inc\n"
            "    assert inc(5) == 6\n"
            "```\n"
        )

    monkeypatch.setattr("fn_adapter.flotris_hetero._post_chat_completion", _fake_post)
    led = Ledger()
    acc, rej = synthesize_heterogeneous_oracle_via_http(
        _sample_task(),
        oracle_base_url="http://127.0.0.1:19999/v1",
        oracle_model="claude-fable-5-2",
        oracle_api_key="tok-demo",
        ledger=led,
    )
    assert captured["base_url"] == "http://127.0.0.1:19999"
    assert "loop_passes" not in captured["body"]
    payload_text = json.dumps(captured["body"])
    assert "SECRET_HIDDEN_ASSERT" not in payload_text
    assert "SECRET_REF" not in payload_text
    assert [n for n, _ in acc] == ["test_inv_safe"]
    assert len(rej) == 1 and rej[0]["reason"] == "forbidden_import:core"
    d = led.to_dict()
    assert d["prompt_tokens"] == 321 and d["completion_tokens"] == 123
    assert any(ev.get("stage") == "hetero_oracle_synth" for ev in led.events)


def test_cross_oracle12_disjoint_and_committed_bundle_integrity(tmp_path: Path):
    co_ids = [t.task_id for t in CROSS_ORACLE12_TASKS]
    ho_ids = {t.task_id for t in load_heldout50_tasks()}
    assert len(co_ids) == 12 and len(set(co_ids)) == 12
    assert HARD16_IDS.isdisjoint(co_ids)
    assert ho_ids.isdisjoint(co_ids)

    bundle_path = Path("outputs/cross_oracle12_claude_oracles.json")
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert raw["task_count"] == 12
    assert raw["total_oracle_tests"] == 96
    assert raw["rejected"] == {}
    loaded = load_oracle_bundle(bundle_path)
    assert set(loaded.keys()) == set(co_ids)
    assert all(len(v) == 8 for v in loaded.values())

    # CLI public-only export works cleanly
    out_specs = tmp_path / "pub.json"
    rc = hetero_main(["--suite", "cross_oracle12", "--export-public-specs", str(out_specs)])
    assert rc == 0
    exported = json.loads(out_specs.read_text(encoding="utf-8"))
    assert len(exported) == 12
    assert all("hidden_test" not in item and "reference_edits" not in item for item in exported)
