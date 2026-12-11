"""Unit tests for the model-separated FLoTriS adapter architecture (`flotris_core`, `flotris_q38`, `flotris_q4`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from fn_adapter.bench_realistic import PUBLIC, RealisticTask, _run_real_pytest
from fn_adapter.cross_verify_plugin import TestOutcome
from fn_adapter.flotris_core import (
    MAX_PACKET_BYTES,
    CounterexamplePacket,
    Ledger,
    stable_sha256,
)
from fn_adapter.flotris_q38 import (
    Q38StagePolicy,
    StageBoundaryDepthController,
    StateEpochMismatchError,
)
from fn_adapter.flotris_q4 import (
    Q4AdapterConfig,
    Q4KPlanConfig,
    run_q4_auto_salvage,
    run_q4_execution_search,
    run_q4_oracle_gated_kplan,
)
from fn_adapter.option_a_harness import Generation

REPO_ROOT = Path(__file__).resolve().parents[1]


def _imported_module_names(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module)
    return names


def test_strict_module_isolation_between_core_q38_and_q4():
    core_imps = _imported_module_names(REPO_ROOT / "fn_adapter" / "flotris_core.py")
    q38_imps = _imported_module_names(REPO_ROOT / "fn_adapter" / "flotris_q38.py")
    q4_imps = _imported_module_names(REPO_ROOT / "fn_adapter" / "flotris_q4.py")
    assert not any("flotris_q38" in m or "flotris_q4" in m for m in core_imps)
    assert not any("flotris_q4" in m for m in q38_imps)
    assert not any("flotris_q38" in m for m in q4_imps)


def test_counterexample_packet_compact_size_and_roundtrip():
    pkt = CounterexamplePacket(
        task_id="demo_task",
        spec_hash=stable_sha256("spec")[:16],
        candidate_hash=stable_sha256({"src/a.py": "x=1"})[:16],
        shrunk_input="x" * 1500,
        observed="WA",
        oracle_kind="invariant",
        hardness="hard",
        repro_cmd="pytest -k test_inv_edge",
        test_name="test_inv_edge",
        expected="e" * 1500,
        actual="a" * 1500,
        seed=42,
    )
    compact = pkt.to_compact_json()
    assert len(compact.encode("utf-8")) <= MAX_PACKET_BYTES
    restored = CounterexamplePacket.from_dict(json.loads(compact))
    assert restored.task_id == "demo_task"
    assert restored.hardness == "hard"
    assert restored.observed == "WA"


def test_q38_stage_boundary_controller_fast_pass_and_escalation():
    ctrl = StageBoundaryDepthController(Q38StagePolicy(initial_depth=1, escalated_depth=2, initial_lora="off", escalated_lora="pass2"))
    ledger = Ledger()
    prefix = [{"role": "user", "content": "solve x"}]

    # 1. T=1 passes -> no escalation, lora stays off (0% math/direct tax).
    seen_epochs = []
    out_ok = ctrl.run_adaptive(
        prefix_messages=prefix,
        run_stage_fn=lambda ep, params: (seen_epochs.append((ep, params)) or {"public_ok": True, "prompt_tokens": 100, "completion_tokens": 50}),
        ledger=ledger,
    )
    assert out_ok["escalated"] is False
    assert len(seen_epochs) == 1
    assert seen_epochs[0][1]["loop_passes"] == 1
    assert seen_epochs[0][1]["super_scale"] == 0.0

    # 2. T=1 fails -> fresh StateEpoch at T=2 with explicit prefix re-eval.
    ctrl2 = StageBoundaryDepthController(Q38StagePolicy(initial_depth=1, escalated_depth=2, initial_lora="off", escalated_lora="pass2"))
    seen2 = []

    def _fail_then_pass(ep, params):
        seen2.append((ep, params))
        return {"public_ok": ep.depth == 2, "prompt_tokens": 120, "completion_tokens": 60}

    out_esc = ctrl2.run_adaptive(prefix_messages=prefix, run_stage_fn=_fail_then_pass)
    assert out_esc["escalated"] is True
    assert len(seen2) == 2
    assert seen2[0][0].epoch_id == 1 and seen2[1][0].epoch_id == 2
    assert seen2[1][1]["loop_passes"] == 2
    assert out_esc["transitions"][1]["requires_prefix_reeval"] is True

    # Stale epoch reuse must fail closed.
    with pytest.raises(StateEpochMismatchError):
        ctrl2.assert_epoch(seen2[0][0], depth=2, lora_mode="pass2", prefix_hash=seen2[0][0].prefix_hash)


def _toy_task() -> RealisticTask:
    return RealisticTask(
        task_id="toy_clamp",
        family="test",
        prompt="Fix clamp(x, lo, hi) in src/core.py according to docs/spec.md.",
        files={
            "docs/spec.md": "clamp(x, lo, hi) returns lo if x < lo, hi if x > hi, else x. Raises ValueError if lo > hi.",
            "src/core.py": "def clamp(x, lo, hi):\n    return x\n",
            PUBLIC: "from core import clamp\ndef test_public():\n    assert clamp(5, 0, 10) == 5\n    assert clamp(-1, 0, 10) == 0\n",
        },
        hidden_test="from core import clamp\nimport pytest\ndef test_hi():\n    assert clamp(20, 0, 10) == 10\n    with pytest.raises(ValueError):\n        clamp(5, 10, 0)\n",
        reference_edits={},
        public_test_count=1,
        hidden_test_count=1,
    )


class _ScriptedBackend:
    def __init__(self, replies: list[Generation]):
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def start_attempt(self, *, seed: int, timeout_s: float) -> None:
        pass

    def count_prefill(self, body: dict, *, headers: dict, timeout_s: float) -> int:
        return 100

    def generate(self, body: dict, *, headers: dict, timeout_s: float) -> Generation:
        self.calls.append(body)
        return self._replies.pop(0)


def _tc(call_id: str, name: str, args: dict[str, Any]) -> Generation:
    return Generation(
        message={
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }],
        },
        finish_reason="tool_calls",
        completion_tokens=40,
        prompt_tokens=100,
    )


def test_q4_auto_test_stagnation_ghost_recovery_and_inline_oracle_repair():
    task = _toy_task()
    # Turn 1: ghost empty turn (tools=[]) -> must recover cleanly
    # Turn 2: run_python probe 1
    # Turn 3: run_python probe 2 -> must trigger stagnation_directive
    # Turn 4: edit_file passes public tests, fails oracle invariant -> inline oracle_counterexamples returned!
    # Turn 5: edit_file fixes oracle invariant -> auto_public_test + oracle pass -> atomic_auto_submit!
    replies = [
        Generation(message={"role": "assistant", "content": "Thinking..."}, finish_reason="stop", completion_tokens=20, prompt_tokens=100),
        _tc("c1", "run_python", {"code": "print(1)"}),
        _tc("c2", "run_python", {"code": "print(2)"}),
        _tc("c3", "edit_file", {
            "path": "src/core.py",
            "old_text": "    return x\n",
            "new_text": "    return max(lo, x)\n",
        }),
        _tc("c4", "edit_file", {
            "path": "src/core.py",
            "old_text": "    return max(lo, x)\n",
            "new_text": "    if lo > hi:\n        raise ValueError('lo > hi')\n    return max(lo, min(hi, x))\n",
        }),
    ]
    backend = _ScriptedBackend(replies)

    def _oracle_runner(fm, nm, src):
        ns: dict[str, Any] = {}
        exec(fm["src/core.py"], ns)
        fn = ns["clamp"]
        try:
            assert fn(20, 0, 10) == 10
            try:
                fn(5, 10, 0)
                raise AssertionError("did not raise ValueError on lo > hi")
            except ValueError:
                pass
            return TestOutcome(nm, True, "", src)
        except Exception as exc:
            return TestOutcome(nm, False, f"{type(exc).__name__}: {exc}", src)

    res = run_q4_execution_search(
        task,
        backend,
        config=Q4AdapterConfig(
            auto_test_on_edit=True,
            atomic_auto_submit=True,
            stagnation_probe_limit=2,
            max_ghost_recoveries=4,
            enable_oracle_first=True,
        ),
        oracle_tests=[("test_inv_bounds", "def test_inv_bounds(): assert clamp(20, 0, 10) == 10")],
        oracle_runner=_oracle_runner,
    )
    assert res.public_ok is True
    assert res.submitted_by == "atomic_auto_submit"
    assert res.ghost_recoveries == 1
    assert res.stagnation_nudges >= 1
    assert res.inline_oracle_triggers == 1
    assert res.oracle_passed == 1 and res.oracle_total == 1
    assert "raise ValueError" in res.edits["src/core.py"]


def test_q4_atomic_checkpoint_prevents_regression_if_later_edit_breaks_public():
    task = _toy_task()
    replies = [
        _tc("c1", "edit_file", {
            "path": "src/core.py",
            "old_text": "    return x\n",
            "new_text": "    return max(lo, x)\n",
        }),
        # Model tries to fix oracle but introduces a bug breaking public test!
        _tc("c2", "edit_file", {
            "path": "src/core.py",
            "old_text": "    return max(lo, x)\n",
            "new_text": "    return -999\n",
        }),
        _tc("c3", "finish", {}),
    ]
    backend = _ScriptedBackend(replies)

    res = run_q4_execution_search(
        task,
        backend,
        config=Q4AdapterConfig(auto_test_on_edit=True, atomic_auto_submit=True, enable_post_cegis_fallback=False),
        oracle_tests=[("test_inv_bounds", "def test_inv_bounds(): pass")],
        oracle_runner=lambda _fm, nm, src: TestOutcome(nm, False, "AssertionError: upper bound", src),
    )
    assert res.public_ok is True
    # Must retain the verified public-passing checkpoint, NEVER the broken `-999` edit!
    assert "max(lo, x)" in res.edits["src/core.py"]
    assert "-999" not in res.edits["src/core.py"]


def test_q4_auto_test_on_edit_handles_infinite_loop_timeout_cleanly():
    import subprocess as sp

    task = _toy_task()
    replies = [
        _tc("c1", "edit_file", {
            "path": "src/core.py",
            "old_text": "    return x\n",
            "new_text": "    while True: pass\n",
        }),
        _tc("c2", "edit_file", {
            "path": "src/core.py",
            "old_text": "    while True: pass\n",
            "new_text": "    return max(lo, min(hi, x))\n",
        }),
    ]
    backend = _ScriptedBackend(replies)
    calls = {"n": 0}

    def _timeout_first(src_map, test_map, timeout_s=15.0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sp.TimeoutExpired(["pytest"], timeout_s)
        return _run_real_pytest(src_map, test_map, timeout_s=timeout_s)

    res = run_q4_execution_search(
        task,
        backend,
        config=Q4AdapterConfig(auto_test_on_edit=True, atomic_auto_submit=True, enable_oracle_first=False),
        run_pytest=_timeout_first,
    )
    assert res.public_ok is True
    assert res.submitted_by == "atomic_auto_submit"
    assert "min(hi, x)" in res.edits["src/core.py"]


def test_q4_v12_oracle_gated_kplan_clean_exit_and_strict_pareto_promotion():
    task = _toy_task()
    # Case 1: A_anchor passes 100% of oracles -> immediate 1x exit, no Plan B spawned!
    calls_made: list[float] = []

    def _make_clean_backend(temp: float):
        calls_made.append(temp)
        return _ScriptedBackend([
            _tc("c1", "edit_file", {
                "path": "src/core.py",
                "old_text": "    return x\n",
                "new_text": "    if lo > hi:\n        raise ValueError()\n    return max(lo, min(hi, x))\n",
            }),
            _tc("c2", "finish", {}),
        ])

    out1 = run_q4_oracle_gated_kplan(
        task,
        _make_clean_backend,
        config=Q4KPlanConfig(oracle_exit_threshold=0.90, enable_post_cegis=False),
        oracle_tests=[("test_inv_1", "def test_inv_1(): pass"), ("test_inv_2", "def test_inv_2(): pass")],
        oracle_runner=lambda _fm, nm, src: TestOutcome(nm, True, "", src),
    )
    assert out1["chosen"] == "A_anchor"
    assert out1["escalated"] is False
    assert calls_made == [0.0]

    # Case 2: A_anchor passes only 1/2 oracles -> Plan B runs fresh with counterexample, passes 2/2 -> strict Pareto promotion!
    seen_prompts: list[str] = []

    def _make_escalate_backend(temp: float):
        if temp == 0.0:
            b = _ScriptedBackend([
                _tc("c1", "edit_file", {
                    "path": "src/core.py",
                    "old_text": "    return x\n",
                    "new_text": "    return max(lo, x)\n",
                }),
                _tc("c2", "finish", {}),
            ])
        else:
            b = _ScriptedBackend([
                _tc("c1", "edit_file", {
                    "path": "src/core.py",
                    "old_text": "    return x\n",
                    "new_text": "    if lo > hi:\n        raise ValueError()\n    return max(lo, min(hi, x))\n",
                }),
                _tc("c2", "finish", {}),
            ])
        orig_gen = b.generate

        def _spy(body, **kw):
            seen_prompts.append(body["messages"][1]["content"])
            return orig_gen(body, **kw)

        b.generate = _spy  # type: ignore[method-assign]
        return b

    def _two_oracles(fm, nm, src):
        code = fm["src/core.py"]
        if nm == "test_inv_lo":
            return TestOutcome(nm, "max(lo" in code, "" if "max(lo" in code else "AssertionError: lo", src)
        return TestOutcome(nm, "min(hi" in code, "" if "min(hi" in code else "AssertionError: hi", src)

    out2 = run_q4_oracle_gated_kplan(
        task,
        _make_escalate_backend,
        config=Q4KPlanConfig(oracle_exit_threshold=0.90, max_escalation_plans=2, enable_post_cegis=False),
        oracle_tests=[("test_inv_lo", "def test_inv_lo(): pass"), ("test_inv_hi", "def test_inv_hi(): pass")],
        oracle_runner=_two_oracles,
    )
    assert out2["escalated"] is True
    assert out2["chosen"] == "Plan_B"
    assert out2["oracle_passed"] == 2 and out2["oracle_total"] == 2
    assert any("STRATEGY B" in p and "test_inv_hi" in p for p in seen_prompts)


def test_q4_v13_rejects_noisy_plus1_partial_promotion_but_accepts_full_sweep_or_plus2():
    task = _toy_task()
    oracles = [(f"test_inv_{i}", f"def test_inv_{i}(): pass") for i in range(4)]

    # Anchor passes 2/4; Plan B passes 3/4 (+1, NOT 100% sweep) -> MUST be rejected under min_pareto_gain=2!
    def _make_backend_partial(temp: float):
        if temp == 0.0:
            code = "    return max(lo, x)  # pass2\n"
        else:
            code = "    return max(lo, x)  # pass3\n"
        return _ScriptedBackend([
            _tc("c1", "edit_file", {"path": "src/core.py", "old_text": "    return x\n", "new_text": code}),
            _tc("c2", "finish", {}),
        ])

    def _runner_partial(fm, nm, src):
        code = fm["src/core.py"]
        idx = int(nm.rsplit("_", 1)[1])
        limit = 3 if "pass3" in code else 2
        return TestOutcome(nm, idx < limit, "" if idx < limit else "AssertionError: fail", src)

    out_rej = run_q4_oracle_gated_kplan(
        task,
        _make_backend_partial,
        config=Q4KPlanConfig(
            oracle_exit_threshold=0.95,
            max_escalation_plans=1,
            min_pareto_gain=2,
            allow_full_oracle_sweep_promotion=True,
            enable_post_cegis=False,
        ),
        oracle_tests=oracles,
        oracle_runner=_runner_partial,
    )
    assert out_rej["chosen"] == "A_anchor"
    assert out_rej["attempts"][1]["promoted"] is False
    assert "rejected_below_min_pareto_gain_+1" in out_rej["attempts"][1]["promo_reason"]

    # Anchor passes 3/4; Plan B passes 4/4 (+1 reaching 100% clean sweep) -> MUST be promoted!
    def _make_backend_sweep(temp: float):
        code = "    return max(lo, x)  # pass3\n" if temp == 0.0 else "    return max(lo, min(hi, x))  # pass4\n"
        return _ScriptedBackend([
            _tc("c1", "edit_file", {"path": "src/core.py", "old_text": "    return x\n", "new_text": code}),
            _tc("c2", "finish", {}),
        ])

    def _runner_sweep(fm, nm, src):
        code = fm["src/core.py"]
        idx = int(nm.rsplit("_", 1)[1])
        limit = 4 if "pass4" in code else 3
        return TestOutcome(nm, idx < limit, "" if idx < limit else "AssertionError: fail", src)

    out_acc = run_q4_oracle_gated_kplan(
        task,
        _make_backend_sweep,
        config=Q4KPlanConfig(
            oracle_exit_threshold=0.95,
            max_escalation_plans=1,
            min_pareto_gain=2,
            allow_full_oracle_sweep_promotion=True,
            enable_post_cegis=False,
        ),
        oracle_tests=oracles,
        oracle_runner=_runner_sweep,
    )
    assert out_acc["chosen"] == "Plan_B"
    assert out_acc["attempts"][1]["promoted"] is True
    assert "strict_pareto_full_sweep_+1" in out_acc["attempts"][1]["promo_reason"]


def test_q4_default_enforces_deletion_rule_zero_overhead_auto_salvage():
    """Default `Q4KPlanConfig()` and `run_q4_auto_salvage()` skip self-oracle & K-Plan (1.00x)."""
    from dataclasses import replace

    task = replace(_toy_task(), max_turns=2)
    oracle_synth_called = {"n": 0}
    cegis_called = {"n": 0}
    temps_seen: list[float] = []

    def _make_salvage_backend(temp: float):
        temps_seen.append(temp)
        # Edits correctly to pass public tests, then stops WITHOUT calling finish() -> Auto-Salvage recovers it!
        return _ScriptedBackend([
            _tc("c1", "edit_file", {
                "path": "src/core.py",
                "old_text": "    return x\n",
                "new_text": "    if lo > hi:\n        raise ValueError()\n    return max(lo, min(hi, x))\n",
            }),
            Generation(
                message={"role": "assistant", "content": "Done editing.", "tool_calls": []},
                finish_reason="stop",
                completion_tokens=20,
                prompt_tokens=100,
            ),
        ])

    out_default = run_q4_oracle_gated_kplan(
        task,
        _make_salvage_backend,
        oracle_synth_fn=lambda _t: (oracle_synth_called.__setitem__("n", oracle_synth_called["n"] + 1) or []),
        cegis_repair_fn=lambda _t, _e, _f: (cegis_called.__setitem__("n", cegis_called["n"] + 1) or None),
    )
    assert out_default["chosen"] == "A_anchor"
    assert out_default["public_ok"] is True
    assert out_default["anchor_public_ok"] is True
    assert out_default["escalated"] is False
    assert out_default["reason"] == "anchor_auto_salvage_default"
    assert out_default["attempts"][0]["salvaged"] is True
    assert oracle_synth_called["n"] == 0
    assert cegis_called["n"] == 0
    assert temps_seen == [0.0]

    # Direct 1.00x entry point behaves identically
    out_direct = run_q4_auto_salvage(task, _make_salvage_backend(0.0))
    assert out_direct["public_ok"] is True
    assert out_direct["salvaged"] is True
    assert out_direct["escalated"] is False
    assert out_direct["reason"] == "auto_salvage_recovered"

    # Experimental / external-oracle factories still opt in explicitly
    exp_cfg = Q4KPlanConfig.experimental_v13()
    assert exp_cfg.enable_self_oracle is True and exp_cfg.max_escalation_plans == 2 and exp_cfg.min_pareto_gain == 2
    ext_cfg = Q4KPlanConfig.external_oracle_kplan()
    assert ext_cfg.enable_self_oracle is True and ext_cfg.oracle_exit_threshold == 1.0 and ext_cfg.min_pareto_gain == 1
