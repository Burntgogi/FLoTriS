"""Property & invariant tests for the APEX Verification Engine (CEGIS, Differential Oracle, Warm-Handoff, Proxy)."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.request

from fn_adapter.apex_engine import (
    ApexConfig,
    CandidateRunResult,
    _merge_warm_edits,
    run_apex_task,
)
from fn_adapter.bench_realistic import PUBLIC, RealisticTask
from fn_adapter.cross_verify_plugin import (
    CandidatePatch,
    PartialCheckpoint,
    TestOutcome,
    build_candidate_unified_diff,
    build_warm_handoff_task,
    combine_split_test_suites,
    evaluate_pareto_cegis_acceptance,
    extract_partial_workspace_from_trajectory,
    parse_cegis_repair_response,
    select_best_candidate_apex,
    select_best_partial_checkpoint,
)
from fn_adapter.proxy import ProxyPolicyConfig, apply_request_policy
from fn_adapter.proxy_server import ProxyState, make_handler


def _dummy_task() -> RealisticTask:
    return RealisticTask(
        task_id="toy_math",
        family="toy",
        prompt="Fix src/calc.py according to docs/spec.md.",
        files={
            "docs/spec.md": "# calc\nReturn abs(x) + helper_bias(y).",
            "src/calc.py": "from helper import bias\ndef compute(x, y):\n    return x + bias(y)\n",
            "src/helper.py": "def bias(y):\n    return y\n",
            PUBLIC: "from calc import compute\ndef test_pos():\n    assert compute(2, 1) == 3\n",
        },
        hidden_test="from calc import compute\ndef test_neg():\n    assert compute(-2, 1) == 3\n",
        reference_edits={"src/calc.py": "from helper import bias\ndef compute(x, y):\n    return abs(x) + bias(y)\n"},
        public_test_count=1,
        hidden_test_count=1,
    )


def test_combine_split_test_suites_isolates_identical_helper_names():
    s1 = "def _h():\n    return 10\ndef test_one():\n    assert _h() == 10\n"
    s2 = "def _h():\n    return 99\ndef test_one():\n    assert _h() == 99\n"
    combined = combine_split_test_suites([("spec", s1), ("meta", s2)])
    assert [nm for nm, _ in combined] == ["spec__test_one", "meta__test_one"]
    assert "return 10" in combined[0][1] and "return 99" not in combined[0][1]
    assert "return 99" in combined[1][1] and "return 10" not in combined[1][1]


def test_pareto_cegis_gate_strict_anti_regression():
    # Rejects if public fails
    ok, r = evaluate_pareto_cegis_acceptance({"t1"}, {"t1", "t2"}, repaired_public_ok=False)
    assert not ok and "public" in r
    # Rejects trade-off even if total count increased! (lost t2!)
    ok, r = evaluate_pareto_cegis_acceptance({"t1", "t2"}, {"t1", "t3", "t4"}, repaired_public_ok=True)
    assert not ok and "regressed" in r
    # Rejects identical set (no strict gain)
    ok, r = evaluate_pareto_cegis_acceptance({"t1", "t2"}, {"t1", "t2"}, repaired_public_ok=True)
    assert not ok and "no_strict_gain" in r
    # Accepts strict Pareto superset with public_ok
    ok, r = evaluate_pareto_cegis_acceptance({"t1", "t2"}, {"t1", "t2", "t3"}, repaired_public_ok=True)
    assert ok and "+1" in r


def test_parse_cegis_repair_response_guards_paths_and_syntax():
    allowed = {"src/calc.py"}
    assert parse_cegis_repair_response("NO_BUG", allowed) is None
    assert parse_cegis_repair_response("```json\n{\"files\": {\"tests/test_hidden.py\": \"x=1\"}}\n```", allowed) is None
    assert parse_cegis_repair_response("{\"files\": {\"src/calc.py\": \"def bad(:\"}}", allowed) is None
    good = parse_cegis_repair_response("```json\n{\"files\": {\"src/calc.py\": \"def compute(x, y):\\n    return abs(x) + y\"}}\n```", allowed)
    assert good == {"src/calc.py": "def compute(x, y):\n    return abs(x) + y\n"}
    py_fb = parse_cegis_repair_response("```python\ndef compute(x, y):\n    return abs(x) + y\n```", allowed)
    assert py_fb == {"src/calc.py": "def compute(x, y):\n    return abs(x) + y\n"}


def test_differential_tiebreak_breaks_tie_and_preserves_anchor_on_second_tie():
    task = _dummy_task()
    c_a = CandidatePatch("A_base", {"src/calc.py": "def compute(x, y):\n    return x + y  # buggy\n"}, True)
    c_c = CandidatePatch("C_diverse", {"src/calc.py": "def compute(x, y):\n    return abs(x) + y  # fixed\n"}, True)
    base_tests = "def test_t1():\n    pass\ndef test_t2():\n    pass\n"

    called = {"n": 0}

    def _diff_gen(e1, e2):
        called["n"] += 1
        assert build_candidate_unified_diff({"src/calc.py": ""}, e1, e2)
        return "def test_diff_neg():\n    pass\n"

    def _runner(fm, tsrc):
        if "test_diff_neg" in tsrc:
            return "abs(x)" in fm["src/calc.py"]
        return True

    dec, meta = select_best_candidate_apex(task, [c_a, c_c], base_tests, differential_test_generator=_diff_gen, test_runner=_runner)
    assert called["n"] == 1
    assert meta["differential_triggered"] is True
    assert dec.chosen_name == "C_diverse"
    assert dec.reason == "C_diverse_won_differential_tiebreak"

    # When differential tests also tie, anchor A_base MUST be preserved
    dec2, _ = select_best_candidate_apex(task, [c_a, c_c], base_tests, differential_test_generator=_diff_gen, test_runner=lambda _fm, _ts: True)
    assert dec2.chosen_name == "A_base"


def test_warm_handoff_replay_and_multifile_merge_preserves_untouched_files():
    task = _dummy_task()
    msgs = [
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({
                "path": "src/helper.py", "old_text": "return y", "new_text": "return y * 2"
            })}},
            {"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({
                "path": "src/calc.py", "old_text": "NONEXISTENT", "new_text": "broken"
            })}},
            {"id": "c3", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": True, "result": {"edited": "src/helper.py"}})},
        {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"ok": False, "result": {"error": "edit_mismatch"}})},
        {"role": "tool", "tool_call_id": "c3", "content": json.dumps({"ok": False, "result": {"passed": False, "output": "FAILED test_pos"}})},
    ]
    ckpt = extract_partial_workspace_from_trajectory(task, "A_base", msgs)
    assert ckpt.syntax_ok is True
    assert "src/helper.py" in ckpt.edits and "src/calc.py" not in ckpt.edits
    assert "FAILED" in ckpt.last_test_output

    warm = build_warm_handoff_task(task, ckpt)
    assert warm.files["src/helper.py"] == ckpt.edits["src/helper.py"]
    assert "[WARM-HANDOFF CHECKPOINT]" in warm.prompt

    # Rescue agent only edits src/calc.py -> _merge_warm_edits MUST keep src/helper.py from checkpoint!
    merged = _merge_warm_edits(task, ckpt, {"src/calc.py": task.reference_edits["src/calc.py"]})
    assert set(merged.keys()) == {"src/helper.py", "src/calc.py"}
    assert "return y * 2" in merged["src/helper.py"]
    assert "abs(x)" in merged["src/calc.py"]


def test_apex_engine_all_four_regimes_end_to_end():
    task = _dummy_task()
    buggy_edits = {"src/calc.py": "from helper import bias\ndef compute(x, y):\n    return x + bias(y) + 0\n"}
    fixed_edits = dict(task.reference_edits)
    two_tests = "def test_a():\n    pass\ndef test_b():\n    pass\n"
    cfg = ApexConfig(min_clean_exit_tests=2, max_test_workers=1)

    def _outcome_runner(fm, nm, _src):
        if "meta__" in nm:
            ok = "abs(x)" in fm["src/calc.py"]
            return TestOutcome(nm, ok, "" if ok else "AssertionError: neg failed", "def test_meta(): assert False")
        return TestOutcome(nm, True, "", "")

    def _hidden(t, edits):
        return "abs(x)" in edits.get("src/calc.py", "")

    # Regime A: 2-Candidate Consensus Early-Exit (runs C_diverse + A_base, skips B_super!)
    calls_a = []

    def _cand_a(t, **kw):
        calls_a.append(kw["name"])
        return CandidateRunResult(CandidatePatch(kw["name"], fixed_edits, True), {"name": kw["name"]},
                                  PartialCheckpoint(kw["name"], fixed_edits, True, 1, 1, ""))

    res_a = run_apex_task(
        task, config=cfg, run_candidate=_cand_a,
        gen_spec_tests=lambda _t: two_tests, gen_meta_tests=lambda _t: two_tests,
        gen_diff_tests=lambda _t, _e1, _e2: "", cegis_repair=lambda _t, _c, _f: None,
        public_verifier=lambda _t, _e: True, test_runner=_outcome_runner, hidden_grader=_hidden,
    )
    assert res_a["chosen_pass"] is True
    assert calls_a == ["C_diverse", "A_base"]  # 2-Candidate Consensus Early-Exit (skipped B_super!)

    # Regime B: Stage 1 fails metamorphic test -> CEGIS heals it -> A_base fails -> C_diverse_cegis wins!
    calls_b = []

    def _cand_b(t, **kw):
        calls_b.append(kw["name"])
        return CandidateRunResult(CandidatePatch(kw["name"], buggy_edits, True), {"name": kw["name"]},
                                  PartialCheckpoint(kw["name"], buggy_edits, True, 1, 1, ""))

    res_b = run_apex_task(
        task, config=cfg, run_candidate=_cand_b,
        gen_spec_tests=lambda _t: two_tests, gen_meta_tests=lambda _t: two_tests,
        gen_diff_tests=lambda _t, _e1, _e2: "",
        cegis_repair=lambda _t, _c, fails: fixed_edits if fails else None,
        public_verifier=lambda _t, _e: True, test_runner=_outcome_runner, hidden_grader=_hidden,
    )
    assert res_b["chosen_pass"] is True
    assert res_b["chosen"] == "C_diverse_cegis"
    assert calls_b == ["C_diverse", "A_base", "B_super"]

    # Regime C (b_tree_split_merge regression lock!): candidate hits max_turns with public_ok=False
    # AFTER writing a syntax-valid workspace that passes 1/1 public tests -> MUST be Auto-Salvaged!
    calls_c = []

    def _cand_c(t, **kw):
        nm = kw["name"]
        calls_c.append(nm)
        if nm == "B_super":
            return CandidateRunResult(CandidatePatch(nm, {}, False), {"name": nm},
                                      PartialCheckpoint(nm, fixed_edits, True, 1, 10, "1 passed"))
        return CandidateRunResult(CandidatePatch(nm, {}, False), {"name": nm},
                                  PartialCheckpoint(nm, {}, False, 0, 0, "failed"))

    res_c = run_apex_task(
        task, config=cfg, run_candidate=_cand_c,
        gen_spec_tests=lambda _t: two_tests, gen_meta_tests=lambda _t: two_tests,
        gen_diff_tests=lambda _t, _e1, _e2: "", cegis_repair=lambda _t, _c, _f: None,
        public_verifier=lambda _t, _e: True, test_runner=_outcome_runner, hidden_grader=_hidden,
    )
    assert res_c["chosen_pass"] is True
    assert res_c["chosen"] == "B_super"
    assert any("salvaged" in s for s in res_c["stage_path"])
    assert calls_c == ["C_diverse", "A_base", "B_super"]  # Never needed Warm-Handoff!

    # Regime D: All 3 cold candidates fail public_ok -> Evolutionary Warm-Handoff Rescue succeeds!
    calls_d = []

    def _cand_d(t, **kw):
        nm = kw["name"]
        calls_d.append(nm)
        if nm.startswith("R1_"):
            assert "[WARM-HANDOFF CHECKPOINT]" in t.prompt
            return CandidateRunResult(CandidatePatch(nm, fixed_edits, True), {"name": nm},
                                      PartialCheckpoint(nm, fixed_edits, True, 1, 1, ""))
        return CandidateRunResult(CandidatePatch(nm, {}, False), {"name": nm},
                                  PartialCheckpoint(nm, buggy_edits, True, 0, 2, "FAILED test_pos"))

    res_d = run_apex_task(
        task, config=cfg, run_candidate=_cand_d,
        gen_spec_tests=lambda _t: two_tests, gen_meta_tests=lambda _t: two_tests,
        gen_diff_tests=lambda _t, _e1, _e2: "", cegis_repair=lambda _t, _c, _f: None,
        public_verifier=lambda _t, _e: True, test_runner=_outcome_runner, hidden_grader=_hidden,
    )
    assert res_d["chosen_pass"] is True
    assert res_d["chosen"] == "R1_warm_div"
    assert calls_d == ["C_diverse", "A_base", "B_super", "R1_warm_div"]


def test_proxy_adaptive_superloop_and_live_apex_verify_endpoint():
    cfg = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_base_passes=2, adaptive_error_passes=3)
    # Plain chat untouched
    plain_req = {"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": "hi"}]}
    out_plain, tel_plain = apply_request_policy(plain_req, cfg)
    assert out_plain == plain_req and tel_plain.adaptive_loop_passes is None

    # Agent error turn boosts loop_passes=3
    err_req = {
        "model": "qwen3.8-flash-next",  # explicit looped id (unknown ids are openai_generic)
        "tools": [{"type": "function", "function": {"name": "run_tests", "parameters": {}}}],
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": json.dumps({"ok": False, "result": {"exit_code": 1}})},
        ],
    }
    out_err, tel_err = apply_request_policy(err_req, cfg)
    assert out_err["loop_passes"] == 3 and tel_err.adaptive_reason == "error_recovery_boost"

    # Delegation-gated mode: plain chat AND undelegated tool turns stay fast T=1;
    # only explicit delegation (header/profile/body flag) activates T=2/T=3!
    gated_cfg = ProxyPolicyConfig(
        enable_adaptive_superloop=True,
        adaptive_require_delegation=True,
        plain_default_loop_passes=1,
        adaptive_base_passes=2,
        adaptive_error_passes=3,
    )
    out_p1, tel_p1 = apply_request_policy(plain_req, gated_cfg)
    assert out_p1["loop_passes"] == 1 and tel_p1.adaptive_reason == "plain_fast_default"
    out_p_exp, _ = apply_request_policy({**plain_req, "loop_passes": 2}, gated_cfg)
    assert out_p_exp["loop_passes"] == 2  # explicit caller request respected

    out_undel, tel_undel = apply_request_policy(err_req, gated_cfg)
    assert out_undel["loop_passes"] == 1 and tel_undel.adaptive_reason == "undelegated_fast_default"

    out_del_hdr, tel_del_hdr = apply_request_policy(err_req, gated_cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert out_del_hdr["loop_passes"] == 3 and tel_del_hdr.adaptive_reason == "error_recovery_boost"

    out_del_prof, tel_del_prof = apply_request_policy(err_req, gated_cfg, headers={"X-FN-Profile": "agent"})
    assert out_del_prof["loop_passes"] == 3 and tel_del_prof.adaptive_reason == "error_recovery_boost"

    out_del_body, tel_del_body = apply_request_policy({**err_req, "fn_loop_delegate": True}, gated_cfg)
    assert out_del_body["loop_passes"] == 3 and "fn_loop_delegate" not in out_del_body and tel_del_body.adaptive_reason == "error_recovery_boost"

    # Live HTTP POST /fn-proxy/apex-verify
    cfg.enable_apex_http = True  # APEX HTTP endpoints are opt-in (v0.2.0-beta.1)
    cfg.apex_auth_token = "test-apex-token"
    state = ProxyState("http://127.0.0.1:9", "", cfg)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        body = {
            "task_id": "toy",
            "prompt": "fix abs",
            "files": {
                "src/calc.py": "def compute(x):\n    return x\n",
                "tests/test_public.py": "from calc import compute\ndef test_p(): assert compute(2) == 2\n",
            },
            "candidates": [
                {"name": "A", "edits": {"src/calc.py": "def compute(x):\n    return x\n"}, "public_ok": True},
                {"name": "B", "edits": {"src/calc.py": "def compute(x):\n    return abs(x)\n"}, "public_ok": True},
            ],
            "generated_test_source": "from calc import compute\ndef test_neg():\n    assert compute(-5) == 5\n",
            "enable_differential": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/fn-proxy/apex-verify",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-apex-token"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["chosen_name"] == "B"
        assert resp["valid_tests"] == 1
        assert state.stats["apex_verify_calls"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
