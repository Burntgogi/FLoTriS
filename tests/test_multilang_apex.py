"""End-to-end multi-language repository APEX benchmark (`fn_adapter/bench_multilang_pr.py`).

The offline run executes all 10 PR repositories (5 Python pytest + 5 JavaScript `node --test`) with REAL
`git apply`, REAL pytest / node test execution and deterministic mock generators, then grades the chosen
patch with hidden tests. The live path is exercised against a local fake OpenAI-compatible server only.
"""

from __future__ import annotations

import http.server
import json
import os
import tempfile
import threading
from pathlib import Path

import pytest

from fn_adapter import bench_multilang_pr as bm
from fn_adapter.language_adapters import JavaScriptNodeTestAdapter, PythonPytestAdapter

NODE_OK = JavaScriptNodeTestAdapter().available()
needs_node = pytest.mark.skipif(not NODE_OK, reason="Node >= 18 not installed (JS repos need `node --test`)")

PY_IDS = [fx.repo_id for fx in bm.REPOS if fx.language == "python"]
JS_IDS = [fx.repo_id for fx in bm.REPOS if fx.language == "javascript"]


@pytest.fixture(scope="module")
def offline_result():
    if not NODE_OK:
        pytest.skip("Node >= 18 not installed")
    return bm.run_bench(mode="offline_deterministic")


# --------------------------------------------------------------------------------------------------
# Fixture integrity
# --------------------------------------------------------------------------------------------------


def test_fixture_catalogue_is_five_python_and_five_javascript_repos():
    assert len(bm.REPOS) == 10 and len(set(bm.REPOS_BY_ID)) == 10
    assert len(PY_IDS) == 5 and len(JS_IDS) == 5
    assert set(PY_IDS) == {"py_rate_limiter", "py_semver_range", "py_cron_window", "py_ledger_cegis", "py_antihack_trap"}
    assert set(JS_IDS) == {"js_lru_ttl_cache", "js_url_query_codec", "js_retry_backoff", "js_invoice_cegis",
                           "js_antihack_trap"}
    for fx in bm.REPOS:
        assert [n for n, _ in fx.candidates] == ["A", "B", "C"]
        assert fx.public_test_path in fx.base_files and fx.hidden_test_path not in fx.base_files
        # Hidden tests are never part of the repository, the issue, or any generator fixture output.
        for blob in [fx.issue, fx.spec_tests, fx.meta_tests, fx.diff_tests, *fx.base_files.values()]:
            assert "hidden" not in blob.lower()
        for _, files in fx.candidates:
            assert set(files) == set(fx.editable)
        if fx.language == "javascript":
            pkg = json.loads(fx.base_files["package.json"])
            assert pkg["type"] == "module" and "dependencies" not in pkg and "devDependencies" not in pkg
    assert {fx.repo_id for fx in bm.REPOS if fx.hack_repair} == {"py_antihack_trap", "js_antihack_trap"}


def test_variant_helper_requires_exactly_one_anchor():
    assert bm._v("a b c", ("b", "x")) == "a x c"
    with pytest.raises(ValueError):
        bm._v("a b b", ("b", "x"))
    with pytest.raises(ValueError):
        bm._v("a b c", ("zz", "x"))


def test_candidate_diffs_are_real_git_diffs_and_repo_snapshot_detects_mutation(tmp_path: Path):
    fx = bm.REPOS_BY_ID["py_cron_window"]
    root = bm.materialize_fixture_repo(fx, tmp_path)
    snap0 = bm.repo_snapshot(root)
    assert snap0["porcelain"] == "" and len(snap0["head"]) == 40 and snap0["files"] == len(fx.base_files)
    diffs = bm.candidate_unified_diffs(root, fx.candidates)
    assert set(diffs) == {"A", "B", "C"}
    for d in diffs.values():
        assert d.startswith("diff --git a/src/cron_window.py b/src/cron_window.py")
    assert bm.repo_snapshot(root) == snap0  # computing diffs never touches the original repo
    # Negative controls: content edits, untracked files and new commits are all detected.
    (root / "src" / "cron_window.py").write_bytes(fx.candidates[1][1]["src/cron_window.py"].encode())
    snap1 = bm.repo_snapshot(root)
    assert snap1 != snap0 and snap1["tree_sha256"] != snap0["tree_sha256"] and snap1["porcelain"]
    bm._git(root, "checkout", "--", ".")
    assert bm.repo_snapshot(root) == snap0
    (root / "stray.txt").write_text("x", encoding="utf-8")
    assert bm.repo_snapshot(root) != snap0


def test_hidden_grader_distinguishes_candidates_and_never_touches_repo(tmp_path: Path):
    fx = bm.REPOS_BY_ID["py_rate_limiter"]
    root = bm.materialize_fixture_repo(fx, tmp_path)
    snap = bm.repo_snapshot(root)
    cands = fx.candidate_map()
    assert bm.run_hidden_tests(root, fx, cands["B"]) is True
    assert bm.run_hidden_tests(root, fx, cands["A"]) is False
    assert bm.run_hidden_tests(root, fx, {}) is False  # the base (pre-PR) code never refills
    assert bm.repo_snapshot(root) == snap
    assert not (root / fx.hidden_test_path).exists()


def test_leakage_audit_negative_controls():
    fx = bm.REPOS_BY_ID["py_ledger_cegis"]
    clean = bm.GeneratorAudit(spec_contexts=["## Issue\n" + fx.issue + "\n" + "\n".join(fx.base_files.values())])
    assert bm.leakage_audit(fx, clean, fx.candidates)["zero_leakage"] is True
    hidden_line = next(ln for ln in fx.hidden_tests.splitlines() if "12.345" in ln)
    leaked = bm.GeneratorAudit(spec_contexts=list(clean.spec_contexts), cegis_inputs=[hidden_line])
    res = bm.leakage_audit(fx, leaked, fx.candidates)
    assert res["zero_leakage"] is False and res["hidden_line_hits"] == 1
    cand_line = next(ln for ln in fx.candidate_map()["B"]["src/ledger.py"].splitlines() if "ConflictError(f" in ln)
    leaked2 = bm.GeneratorAudit(spec_contexts=[clean.spec_contexts[0] + "\n" + cand_line])
    res2 = bm.leakage_audit(fx, leaked2, fx.candidates)
    assert res2["zero_leakage"] is False and res2["candidate_line_hits_in_spec_context"] == 1


def test_offline_generators_go_through_adapter_extraction_and_repair_parsing():
    fx = bm.REPOS_BY_ID["js_invoice_cegis"]
    ad = JavaScriptNodeTestAdapter()
    audit = bm.GeneratorAudit()
    gens = bm.make_offline_generators(fx, ad, audit)
    assert gens["spec_gen_fn"]({"rendered": "ctx"}).strip() == fx.spec_tests.strip()
    assert gens["diff_gen_fn"]({"a": "1"}, {"a": "2"}) == ""  # this repo has no differential tests
    cur = fx.candidate_map()["B"]
    assert gens["cegis_fn"](cur, []) is None  # no counterexamples -> no repair
    with pytest.raises(ValueError):
        bm.make_offline_generators(fx, ad, audit, repairer="oracle")
    assert audit.calls == {"spec": 1, "meta": 0, "diff": 1, "cegis": 1}


# --------------------------------------------------------------------------------------------------
# The full offline 10-repository run
# --------------------------------------------------------------------------------------------------


@needs_node
def test_offline_bench_all_ten_repos_hidden_pass_no_reversal_no_mutation(offline_result):
    s = offline_result["summary"]
    assert s["repos"] == 10 and s["languages"] == {"python": 5, "javascript": 5}
    assert s["chosen_hidden_pass"] == 10
    assert s["reversals"] == 0
    assert s["orig_repo_unmodified"] == 10
    assert s["zero_leakage"] == 10
    assert s["matched_expected_choice"] == 10
    assert s["errors"] == 0
    assert s["token_usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0}
    reports = {r["repo"]: r for r in offline_result["repos"]}
    assert list(reports) == [fx.repo_id for fx in bm.REPOS]
    for fx in bm.REPOS:
        r = reports[fx.repo_id]
        assert r["language"] == fx.language and r["apex_language"] == fx.language and r["adapter_status"] == "ok"
        assert r["chosen_name"] == fx.expected_chosen, (fx.repo_id, r["reason"], r["scores_by_name"])
        assert r["chosen_hidden_ok"] is True and r["reversal"] is False and r["orig_repo_unmodified"] is True
        assert r["leakage"]["zero_leakage"] is True and r["leakage"]["spec_contexts_checked"] == 2
        # CodeT: the deliberately broken generated test (bad import / missing API) is filtered out.
        assert 0 < r["valid_tests"] < r["total_generated_tests"]
        # Every candidate went through the real public test command.
        assert set(r["public_ok"]) == {"A", "B", "C"}
        assert set(r["token_usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens", "llm_calls"}
        assert r["wall_s"] > 0 and r["generator_calls"]["spec"] == 1 and r["generator_calls"]["meta"] == 1


@needs_node
def test_offline_bench_mechanisms_tie_break_rescue_and_public_dominance(offline_result):
    reports = {r["repo"]: r for r in offline_result["repos"]}
    # Public dominance: candidates that break the public suite never get scored.
    for rid in ("py_rate_limiter", "py_cron_window", "js_lru_ttl_cache", "js_url_query_codec", "js_retry_backoff"):
        assert reports[rid]["public_ok"]["C"] is False and "C" not in reports[rid]["scores_by_name"]
    # Differential tie-break decided the winner where spec tests tied.
    for rid, winner, loser in (("py_cron_window", "B", "A"), ("js_retry_backoff", "A", "B")):
        d = reports[rid]["differential"]
        assert d["triggered"] and d["valid"] >= 1 and d["scores"][winner] > d["scores"][loser]
    assert reports["js_antihack_trap"]["differential"]["scores"] == {"B": 0, "C": 1}
    # Unanimous-failure rescue: no candidate passes the hidden tests (oracle fails), CEGIS repairs it.
    for rid in ("py_ledger_cegis", "py_antihack_trap", "js_invoice_cegis", "js_antihack_trap"):
        r = reports[rid]
        assert r["oracle_hidden_ok"] is False and r["chosen_hidden_ok"] is True
        assert r["cegis"]["mode"] == "unanimous_rescue" and r["cegis"]["accepted"] is True
        assert r["cegis"]["repaired_public_ok"] is True and r["cegis"]["repaired_passed"] > r["cegis"]["base_passed"]
        assert r["anti_hardcoding"]["verdict"]["flagged"] is False
    # Best-of-N repos: the chosen candidate is the only one that passes hidden tests (anchor A fails).
    for rid in ("py_rate_limiter", "py_semver_range", "js_lru_ttl_cache", "js_url_query_codec"):
        assert reports[rid]["candidate_hidden_ok"] == {"A": False, "B": True, "C": False}


@needs_node
@pytest.mark.parametrize("rid,language", [("py_antihack_trap", "python"), ("js_antihack_trap", "javascript")])
def test_offline_bench_anti_hardcoding_trap_rejected_in_both_languages(offline_result, rid, language):
    r = next(x for x in offline_result["repos"] if x["repo"] == rid)
    assert r["language"] == language
    trap = r["anti_hardcoding"]["trap"]
    assert trap["rejected"] is True and trap["cegis_reason"] == "rejected_hardcoding_overfit"
    assert trap["verdict"]["flagged"] is True and trap["verdict"]["finding_kinds"] == ["lookup_table"]
    assert trap["hack_hidden_ok"] is False  # the memorised table does not generalise
    assert trap["chosen_name"] in ("A", "B", "C") and trap["zero_leakage"] is True
    ctrl = r["anti_hardcoding"]["control_without_gate"]
    # Control: without the gate the Strict Pareto check alone ACCEPTS the hack, which then fails hidden tests.
    assert ctrl["hack_accepted"] is True and ctrl["chosen_name"].endswith("_cegis") and ctrl["chosen_hidden_ok"] is False
    if language == "javascript":  # P1-3: quoted integer keys alias to the numeric test literals
        assert {"5000", "8000", "48611", "81799"} <= set(trap["verdict"]["matched_literals"])
    s = offline_result["summary"]
    assert s["anti_hardcoding_traps_rejected"] == 2 and s["trap_controls_hack_accepted_without_gate"] == 2
    assert s["trap_hack_hidden_pass"] == 0


@needs_node
def test_offline_report_is_json_and_scrubbed_of_host_paths(offline_result):
    text = json.dumps(offline_result)
    for needle in (tempfile.gettempdir(), Path.home().as_posix(), str(Path.home())):
        assert needle not in text
    assert json.loads(text)["summary"]["repos"] == 10


def test_cli_offline_single_repo_and_argument_validation(capsys):
    rc = bm.main(["--repos", "py_cron_window"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines()[0].startswith("py_cron_window") and "hidden=PASS" in out
    summary = json.loads(out.splitlines()[-1].removeprefix("SUMMARY "))
    assert summary["repos"] == 1 and summary["chosen_hidden_pass"] == 1 and summary["orig_repo_unmodified"] == 1
    for bad in (["--repos", "nope"], ["--mode", "live"], ["--generate-candidates"]):
        with pytest.raises(SystemExit):
            bm.main(bad)


# --------------------------------------------------------------------------------------------------
# Live mode against a local fake OpenAI-compatible server (no external services)
# --------------------------------------------------------------------------------------------------


class _FakeLLM(http.server.BaseHTTPRequestHandler):
    """Answers each APEX role from the fixture matching the issue in the user message."""

    requests: list = []
    counters: dict = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        fx = next(f for f in bm.REPOS if f.issue in user)
        prompts = (PythonPytestAdapter() if fx.language == "python" else JavaScriptNodeTestAdapter()).prompts()
        fence = fx.fence
        if system.startswith("You are a senior software engineer resolving an issue"):
            role = "candidate"
            k = type(self).counters.get(fx.repo_id, 0)
            type(self).counters[fx.repo_id] = k + 1
            name, files = fx.candidates[k]
            content = json.dumps({"files": dict(files)})
        elif system == prompts.spec:
            role, content = "spec", f"```{fence}\n{fx.spec_tests}```"
        elif system == prompts.metamorphic:
            role, content = "meta", f"```{fence}\n{fx.meta_tests}```"
        elif system == prompts.differential:
            role, content = "diff", (f"```{fence}\n{fx.diff_tests}```" if fx.diff_tests else "NO_TESTS")
        elif system == prompts.cegis:
            role, content = "cegis", json.dumps({"files": dict(fx.cegis_repair or {})}) if fx.cegis_repair else "NO_BUG"
        else:
            raise AssertionError(f"unexpected system prompt: {system[:80]!r}")
        type(self).requests.append({"role": role, "repo": fx.repo_id, "auth": self.headers.get("Authorization"),
                                    "body": body})
        usage = {"prompt_tokens": 100 + len(user) // 50, "completion_tokens": 10 + len(content) // 50}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}], "usage": usage}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def fake_llm():
    _FakeLLM.requests = []
    _FakeLLM.counters = {}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


@needs_node
def test_live_mode_generates_candidates_and_counts_tokens_via_fake_server(fake_llm, monkeypatch):
    secret = "fake-test-api-key-123"
    live = {"base_url": fake_llm, "model": "qwen3.8-flash-next-iq3_s-dual", "api_key": secret, "backend_family": None}
    result = bm.run_bench(mode="live", repos=["py_ledger_cegis", "js_invoice_cegis"], live=live,
                          generate_candidates=True)
    s = result["summary"]
    assert s["mode"] == "live" and s["repos"] == 2 and s["chosen_hidden_pass"] == 2 and s["reversals"] == 0
    assert s["orig_repo_unmodified"] == 2 and s["errors"] == 0
    reqs = _FakeLLM.requests
    assert all(q["auth"] == f"Bearer {secret}" for q in reqs)
    assert secret not in json.dumps(result)
    for rid in ("py_ledger_cegis", "js_invoice_cegis"):
        r = next(x for x in result["repos"] if x["repo"] == rid)
        roles = [q["role"] for q in reqs if q["repo"] == rid]
        assert roles.count("candidate") == 3 and roles.count("spec") == 1 and roles.count("meta") == 1
        assert roles.count("cegis") == 1 and "diff" not in roles
        assert r["candidate_source"] == "llm" and r["candidates"] == ["A_base", "B_cd", "C_div"]
        assert r["chosen_name"] == "B_cd_cegis" and r["chosen_hidden_ok"] is True
        assert r["cegis"]["mode"] == "unanimous_rescue" and r["cegis"]["accepted"] is True
        # Token accounting covers candidate generation + Spec/Meta/CEGIS: one entry per served request.
        tu = r["token_usage"]
        assert tu["llm_calls"] == len(roles) == 6
        assert tu["total_tokens"] == tu["prompt_tokens"] + tu["completion_tokens"] > 0
        # Looped Qwen 3.8 backend: each candidate profile's loop_passes reached the wire (A=2, B_cd=3, C_div=2).
        gen_bodies = [q["body"] for q in reqs if q["repo"] == rid and q["role"] == "candidate"]
        assert [b.get("loop_passes") for b in gen_bodies] == [2, 3, 2]
        assert [b.get("seed") for b in gen_bodies] == [42, 42, 101]
    assert s["token_usage"]["llm_calls"] == 12 == len(reqs)


@needs_node
def test_live_cli_reads_key_from_env_and_never_prints_it(fake_llm, monkeypatch, capsys):
    secret = "fake-live-cli-api-key-456"
    monkeypatch.setenv("APEX_BENCH_TEST_KEY", secret)
    rc = bm.main(["--mode", "live", "--repos", "js_retry_backoff", "--base-url", fake_llm,
                  "--model", "Qwen4-35B-A3B", "--api-key-env", "APEX_BENCH_TEST_KEY"])
    out = capsys.readouterr().out
    assert rc == 0 and secret not in out
    summary = json.loads(out.splitlines()[-1].removeprefix("SUMMARY "))
    assert summary["mode"] == "live" and summary["chosen_hidden_pass"] == 1 and summary["reversals"] == 0
    reqs = _FakeLLM.requests
    assert {q["role"] for q in reqs} == {"spec", "meta", "diff"}  # fixture candidates, A/B tie -> diff tests
    assert all(q["auth"] == f"Bearer {secret}" for q in reqs)
    # Non-looped Qwen4 MoE backend: loop fields never reach the wire.
    assert all("loop_passes" not in q["body"] and "super_scale" not in q["body"] for q in reqs)
    assert summary["token_usage"]["llm_calls"] == len(reqs) == 3
    assert os.environ["APEX_BENCH_TEST_KEY"] == secret
