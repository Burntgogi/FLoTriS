"""Regression tests for the independent Phase B audit (P0-1, P0-2, P1-1 .. P1-5, P2-1).

Every test here failed (crash, wrong selection, SyntaxError in a split unit, ...) before its fix.
JS splitter cases execute every split unit with REAL `node --test`; live-mode benchmark cases run only
against a local fake OpenAI-compatible server.
"""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest

from fn_adapter import bench_multilang_pr as bm
from fn_adapter import cross_verify_plugin as cvp
from fn_adapter import repo_apex as ra
from fn_adapter.cross_verify_plugin import (
    TestOutcome,
    _chat_completion_text,
    extract_python_code_block,
    parse_cegis_repair_response,
    scan_json_objects,
    split_pytest_functions,
)
from fn_adapter.language_adapters import JavaScriptNodeTestAdapter, PythonPytestAdapter, _js_mask, split_node_tests
from fn_adapter.proxy import ProxyPolicyConfig
from fn_adapter.proxy_server import ProxyState, make_handler
from fn_adapter.repo_apex import RepoCandidate, verify_repo_candidates

JS = JavaScriptNodeTestAdapter()
NODE_OK = JS.available()
needs_node = pytest.mark.skipif(not NODE_OK, reason="Node >= 18 not installed")


# --------------------------------------------------------------------------------------------------
# P0-1: `<think>` is stripped before Python fences / raw code are extracted
# --------------------------------------------------------------------------------------------------


def test_p0_1_think_draft_fence_is_never_selected():
    text = ("<think>draft ```python\ndef test_wrong(): ...```</think>\n"
            "```python\ndef test_right(): assert 1 == 1```")
    code = extract_python_code_block(text)
    assert "test_right" in code and "test_wrong" not in code
    assert [n for n, _ in split_pytest_functions(code)] == ["test_right"]
    # Also through the Python adapter and when the draft fence inside <think> is the LONGER block.
    long_draft = ("<think>```python\n" + "def test_wrong():\n    assert 0\n" * 20 + "```</think>\n"
                  "```python\ndef test_right():\n    assert 1 == 1\n```")
    assert [n for n, _ in PythonPytestAdapter().split_tests(PythonPytestAdapter().extract_test_code(long_draft))] \
        == ["test_right"]


def test_p0_1_think_prose_without_fences_parses_cleanly():
    code = extract_python_code_block("<think>thinking...</think>\ndef test_right():\n    assert 1 == 1\n")
    assert "thinking" not in code
    units = split_pytest_functions(code)
    assert [n for n, _ in units] == ["test_right"]
    ns: dict = {}
    exec(compile(units[0][1], "<unit>", "exec"), ns)  # the unit is a valid module
    ns["test_right"]()


def test_p0_1_unclosed_think_keeps_only_prefix():
    assert extract_python_code_block("<think>```python\ndef test_wrong(): pass\n```").strip() == ""
    assert "test_pre" in extract_python_code_block("def test_pre():\n    pass\n<think>```python\ndef test_wrong(): pass")


# --------------------------------------------------------------------------------------------------
# P0-2: unchanged generated candidates never crash `--mode live --generate-candidates`
# --------------------------------------------------------------------------------------------------


class _FakeLLM(http.server.BaseHTTPRequestHandler):
    """Fixture-backed fake server; candidates listed in `unchanged` return the exact base file(s)."""

    requests: list = []
    counters: dict = {}
    unchanged: dict = {}  # repo_id -> set of candidate indices answered with the unchanged base file

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        fx = next(f for f in bm.REPOS if f.issue in user)
        prompts = PythonPytestAdapter().prompts()
        if system.startswith("You are a senior software engineer resolving an issue"):
            role = "candidate"
            k = type(self).counters.get(fx.repo_id, 0)
            type(self).counters[fx.repo_id] = k + 1
            if k in type(self).unchanged.get(fx.repo_id, ()):
                files = {p: fx.base_files[p] for p in fx.editable}
            else:
                files = dict(fx.candidates[k][1])
            content = json.dumps({"files": files})
        elif system == prompts.spec:
            role, content = "spec", f"```python\n{fx.spec_tests}```"
        elif system == prompts.metamorphic:
            role, content = "meta", f"```python\n{fx.meta_tests}```"
        elif system == prompts.differential:
            role, content = "diff", (f"```python\n{fx.diff_tests}```" if fx.diff_tests else "NO_TESTS")
        elif system == prompts.cegis:
            role, content = "cegis", json.dumps({"files": dict(fx.cegis_repair)}) if fx.cegis_repair else "NO_BUG"
        else:
            raise AssertionError(f"unexpected system prompt: {system[:80]!r}")
        type(self).requests.append({"role": role, "repo": fx.repo_id})
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def fake_llm():
    _FakeLLM.requests, _FakeLLM.counters, _FakeLLM.unchanged = [], {}, {}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def _live(url: str) -> dict:
    return {"base_url": url, "model": "qwen3.8-flash-next-iq3_s-dual", "api_key": "", "backend_family": None}


def test_p0_2_one_unchanged_generated_candidate_is_dropped_and_rest_proceed(fake_llm):
    _FakeLLM.unchanged = {"py_ledger_cegis": {0}}  # the anchor profile returns the untouched base file
    result = bm.run_bench(mode="live", repos=["py_ledger_cegis"], live=_live(fake_llm), generate_candidates=True)
    r = result["repos"][0]
    assert result["summary"]["errors"] == 0 and "error" not in r
    assert r["candidates"] == ["B_cd", "C_div"]
    gen = r["candidate_generation"]
    assert gen["requested"] == 3 and gen["eligible"] == 2 and gen["dropped"] == {"no_change": ["A_base"]}
    assert [x["status"] for x in gen["records"]] == ["no_change", "ok", "ok"]
    assert r["chosen_name"] is not None and r["orig_repo_unmodified"] is True
    assert r["chosen_hidden_ok"] is True


def test_p0_2_all_unchanged_candidates_record_clean_failure_and_continue(fake_llm):
    _FakeLLM.unchanged = {"py_ledger_cegis": {0, 1, 2}}
    result = bm.run_bench(mode="live", repos=["py_ledger_cegis", "py_cron_window"], live=_live(fake_llm),
                          generate_candidates=True)
    first, second = result["repos"]
    assert first["repo"] == "py_ledger_cegis"
    assert first["error"] == first["reason"] == "no_valid_generated_candidates"
    assert first["candidates"] == [] and first["chosen_name"] is None and first["chosen_hidden_ok"] is False
    assert first["candidate_generation"]["dropped"] == {"no_change": ["A_base", "B_cd", "C_div"]}
    assert first["orig_repo_unmodified"] is True
    # Only the 3 candidate requests were spent on the failed repo; the next repo still ran end to end.
    assert [q["role"] for q in _FakeLLM.requests if q["repo"] == "py_ledger_cegis"] == ["candidate"] * 3
    assert second["repo"] == "py_cron_window" and "error" not in second and second["chosen_name"]
    assert result["summary"]["errors"] == 1 and result["summary"]["repos"] == 2


def test_p0_2_empty_git_diff_is_skipped_for_llm_candidates_but_strict_for_fixtures(tmp_path: Path):
    fx = bm.REPOS_BY_ID["py_cron_window"]
    root = bm.materialize_fixture_repo(fx, tmp_path)
    same = ("same", {p: fx.base_files[p] for p in fx.editable})
    real = fx.candidates[0]
    empty: list[str] = []
    diffs = bm.candidate_unified_diffs(root, [same, real], skip_empty=True, empty_names=empty)
    assert list(diffs) == [real[0]] and empty == ["same"]
    with pytest.raises(ValueError, match="empty diff"):
        bm.candidate_unified_diffs(root, [same])


# --------------------------------------------------------------------------------------------------
# P1-1: CEGIS token budget + reasoning_content / finish_reason handling
# --------------------------------------------------------------------------------------------------


def test_p1_1_repo_cegis_repair_default_budget_is_12288_and_configurable(tmp_path: Path, monkeypatch):
    seen: list[dict] = []

    def fake_post(*, base_url, api_key, body, **kw):
        seen.append(dict(body))
        return "<think>long reasoning</think>\n" + json.dumps({"files": {"src/m.py": "V = 2\n"}})

    monkeypatch.setattr(ra, "_post_chat_completion", fake_post)
    fail = [TestOutcome("t", False, "AssertionError", "def test_t():\n    assert False\n")]
    for model in ("qwen3.8-flash-next-iq3_s-dual", "Qwen4-35B-A3B"):
        out = ra.cegis_repair_repo_via_http(tmp_path, "issue", {"src/m.py": "V = 1\n"}, fail,
                                            base_url="http://x", model=model)
        assert out == {"src/m.py": "V = 2\n"}
    ra.cegis_repair_repo_via_http(tmp_path, "issue", {"src/m.py": "V = 1\n"}, fail, base_url="http://x",
                                  model="Qwen4-35B-A3B", cegis_max_tokens=20000)
    assert [b["max_tokens"] for b in seen] == [12288, 12288, 20000]
    assert ra.DEFAULT_CEGIS_MAX_TOKENS == cvp.DEFAULT_CEGIS_MAX_TOKENS == 12288


def test_p1_1_task_cegis_repair_default_budget_is_12288(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(cvp, "_post_chat_completion", lambda **kw: seen.append(dict(kw["body"])) or "NO_BUG")
    task = cvp.RealisticTask(
        task_id="t", family="f", prompt="p",
        files={"docs/spec.md": "spec", "src/m.py": "V = 1\n", "tests/test_public.py": ""},
        hidden_test="", reference_edits={}, public_test_count=0, hidden_test_count=0,
    )
    fail = [TestOutcome("t", False, "AssertionError", "def test_t():\n    assert False\n")]
    cvp.cegis_repair_patch_via_http(task, {"src/m.py": "V = 2\n"}, fail, base_url="http://x", model="Qwen4-35B-A3B")
    cvp.cegis_repair_patch_via_http(task, {"src/m.py": "V = 2\n"}, fail, base_url="http://x", model="Qwen4-35B-A3B",
                                    cegis_max_tokens=16384)
    assert [b["max_tokens"] for b in seen] == [12288, 16384]


def test_p1_1_chat_completion_text_handles_length_truncation_and_reasoning(capsys):
    sink: dict = {}
    # Truncated inside reasoning: no answer content -> unclosed <think> (every extractor yields nothing),
    # truncation recorded + logged instead of silently swallowed.
    data = {"choices": [{"finish_reason": "length",
                         "message": {"content": None, "reasoning_content": "```python\ndef test_x(): pass\n```"}}]}
    text = _chat_completion_text(data, usage_sink=sink)
    assert text.startswith("<think>")
    assert extract_python_code_block(text).strip() == "" and parse_cegis_repair_response(text, {"src/m.py"}) is None
    assert sink["truncated_calls"] == 1
    err = capsys.readouterr().err
    assert "finish_reason=length" in err and "inside reasoning" in err
    # Truncated answer with content: content is returned cleanly and the truncation is still counted.
    data2 = {"choices": [{"finish_reason": "length", "message": {"content": "NO_BUG", "reasoning_content": "r"}}]}
    assert _chat_completion_text(data2, usage_sink=sink) == "NO_BUG" and sink["truncated_calls"] == 2
    assert "finish_reason=length" in capsys.readouterr().err
    # Normal completion: content wins over reasoning_content, nothing logged.
    data3 = {"choices": [{"finish_reason": "stop", "message": {"content": "ok", "reasoning_content": "r"}}]}
    assert _chat_completion_text(data3, usage_sink=sink) == "ok" and sink["truncated_calls"] == 2
    assert capsys.readouterr().err == ""
    for bad in ({}, {"choices": []}, {"choices": [None]}, [], None):
        assert _chat_completion_text(bad) == ""


def test_p1_1_post_chat_completion_counts_truncation_in_usage_sink():
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            data = json.dumps({"choices": [{"finish_reason": "length",
                                            "message": {"content": "", "reasoning_content": "thinking"}}],
                               "usage": {"prompt_tokens": 3, "completion_tokens": 12288}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sink = ra.new_token_usage()
        out = cvp._post_chat_completion(base_url=f"http://127.0.0.1:{srv.server_address[1]}", api_key="",
                                        body={"model": "Qwen4-35B-A3B", "messages": []}, usage_sink=sink)
    finally:
        srv.shutdown()
        srv.server_close()
    assert out == "<think>thinking" and sink["truncated_calls"] == 1 and sink["completion_tokens"] == 12288
    assert bm._sum_usage(sink)["truncated_calls"] == 1


# --------------------------------------------------------------------------------------------------
# P1-2: JS splitter syntax edge cases, executed with REAL `node --test`
# --------------------------------------------------------------------------------------------------

_JS_HDR = "import { test, it, describe } from 'node:test';\nimport assert from 'node:assert/strict';\n"


def _run_node_units(tmp_path: Path, units: list[tuple[str, str]]) -> dict[str, tuple[int, int, int]]:
    """`{unit: (returncode, tests, pass)}` from a real `node --test` run of each split unit."""
    res: dict[str, tuple[int, int, int]] = {}
    for i, (name, unit) in enumerate(units):
        f = tmp_path / f"u{i}.test.mjs"
        f.write_text(unit, encoding="utf-8", newline="\n")
        p = subprocess.run([JS.node_path() or "node", "--test", str(f)], capture_output=True, text=True,
                           timeout=60, cwd=str(tmp_path))
        stats = {k: int(v) for k, v in (ln[2:].split(" ", 1) for ln in p.stdout.splitlines()
                                         if ln.startswith(("# tests ", "# pass ")))}
        res[name] = (p.returncode, stats.get("tests", 0), stats.get("pass", 0))
    return res


@needs_node
def test_p1_2a_top_level_await_test_calls_split_without_dangling_await(tmp_path: Path):
    src = _JS_HDR + ("await test('a', () => { assert.equal(1, 1); });\nconst k = 2;\n"
                     "await it('b', async () => { assert.equal(k, 2); });\n")
    units = split_node_tests(src)
    assert [n for n, _ in units] == ["test_a", "test_b"]
    for _, u in units:
        assert "await \n" not in u and "await\n" not in u
    assert _run_node_units(tmp_path, units) == {"test_a": (0, 1, 1), "test_b": (0, 1, 1)}


@needs_node
def test_p1_2b_destructured_and_default_object_callback_params(tmp_path: Path):
    src = _JS_HDR + (
        "describe('g', ({ signal }) => {\n"
        "  test('a', (t = {}) => { assert.ok(t); });\n"
        "  test('b', function ({ name } = {}) { assert.ok(name); });\n"
        "  test('e', async ({ signal: s } = {}) => assert.ok(s));\n"
        "});\n"
        "test('c', async ({ signal }) => { assert.ok(signal); });\n"
        "test('empty', ({ a } = {}) => {});\n")
    units = split_node_tests(src)
    assert [n for n, _ in units] == ["test_g_a", "test_g_b", "test_g_e", "test_c"]  # empty test rejected
    res = _run_node_units(tmp_path, units)
    assert all(rc == 0 and tests == 1 and passed == 1 for rc, tests, passed in res.values()), res


@needs_node
def test_p1_2c_loop_generated_tests_inside_describe_are_kept(tmp_path: Path):
    loop_group = ("describe('g', () => {\n  for (const x of [1, 2]) {\n"
                  "    test(`n${x}`, () => { assert.ok(x > 0); });\n  }\n});\n")
    only = split_node_tests(_JS_HDR + loop_group)
    assert [n for n, _ in only] == ["test_g"]
    assert _run_node_units(tmp_path, only) == {"test_g": (0, 2, 2)}
    mixed = split_node_tests(_JS_HDR + loop_group + "describe('h', () => {\n"
                             "  test('x', () => { assert.ok(true); });\n  test('y', () => { assert.ok(1); });\n});\n"
                             "test('solo', () => { assert.ok(true); });\n")
    assert [n for n, _ in mixed] == ["test_g", "test_h_x", "test_h_y", "test_solo"]
    res = _run_node_units(tmp_path, mixed)
    assert res == {"test_g": (0, 2, 2), "test_h_x": (0, 1, 1), "test_h_y": (0, 1, 1), "test_solo": (0, 1, 1)}


@needs_node
def test_p1_2d_postfix_division_and_control_paren_regex(tmp_path: Path):
    src = _JS_HDR + (
        "test('pp', () => { let a = 4; const b = a++ / 2; let x = 6; const y = x-- / 2; "
        "const arr = [3]; const z = arr[0]++ / 3; assert.equal(b + y + z, 6); });\n"
        "test('prefix', () => { let q = 1; const r = ++q / 2; assert.equal(r, 1); });\n"
        "test('ifre', () => { const x = '}'; let hit = false; if (x) /}/.test(x) && (hit = true); assert.ok(hit); });\n"
        "test('wh', () => { let n = 0; while (n < 1) /a/.test('a') && n++; assert.equal(n, 1); });\n"
        "test('div', () => { const f = (v) => v; assert.equal(f(8) / 2 / 2, 2); });\n")
    mask = _js_mask(src)
    assert mask is not None and len(mask) == len(src)
    units = split_node_tests(src)
    assert [n for n, _ in units] == ["test_pp", "test_prefix", "test_ifre", "test_wh", "test_div"]
    res = _run_node_units(tmp_path, units)
    assert all(v == (0, 1, 1) for v in res.values()), res


# --------------------------------------------------------------------------------------------------
# P1-3: JSON repair payload is found by a raw_decode scanner, not a greedy `{.*}` regex
# --------------------------------------------------------------------------------------------------


def test_p1_3_cegis_json_with_prose_braces_before_and_after():
    payload = {"files": {"src/m.py": "def f():\n    return {1: 2}\n"}}
    for text in (
        f"Fixed the {{x}} edge case: {json.dumps(payload)} and also {{y}} stays.",
        f"The set {{1, 2}} was wrong. {json.dumps(payload)}",
        f"{json.dumps(payload)}\nNote: map {{k: v}} preserved {{ok}}.",
        f"<think>{{draft}}</think>Prose {{a}} {json.dumps({'note': 1})} then {json.dumps(payload)} end {{b}}",
    ):
        assert parse_cegis_repair_response(text, {"src/m.py"}) == payload["files"], text
    # The JS adapter shares the parser.
    js_payload = {"files": {"src/a.js": "export const f = () => ({ a: 1 });\n"}}
    text = f"Use {{a}} shape. {json.dumps(js_payload)} Done {{z}}."
    assert scan_json_objects(text)[0] == js_payload
    if NODE_OK:
        assert JS.parse_repair_response(text, {"src/a.js"}) == js_payload["files"]


# --------------------------------------------------------------------------------------------------
# P1-4: passing differential tie-breaker tests are protected by the Strict Pareto Gate
# --------------------------------------------------------------------------------------------------


def _mini_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mini"
    (repo / "src").mkdir(parents=True)
    # newline="\n": LF fixture on every OS (repo_apex preserves an existing file's CRLF endings).
    (repo / "src" / "m.py").write_text("V = 0\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


# Which generated test passes on which implementation (keyed by the `V = ...` marker in src/m.py).
_PASS_TABLE = {
    "A": {"spec__test_s1", "test_d1"},  # anchor: wins the tie-break on differential test d1
    "B": {"spec__test_s2"},
    "R_bad": {"spec__test_s1", "spec__test_s2"},  # gains s2 but REGRESSES differential test d1
    "R_good": {"spec__test_s1", "spec__test_s2", "test_d1"},
}


def _table_runner(_root, edits, name, src):
    marker = edits.get("src/m.py", "").split("'")[1]
    ok = name in _PASS_TABLE[marker]
    return TestOutcome(name, ok, "" if ok else "AssertionError: assert False", src)


def _run_p1_4(tmp_path: Path, repaired_marker: str):
    calls: list = []

    def cegis_fn(cur, fails):
        calls.append(sorted(o.name for o in fails))
        return {"src/m.py": f"V = '{repaired_marker}'\n"}

    res = verify_repo_candidates(
        _mini_repo(tmp_path), "issue",
        [RepoCandidate("A", edits={"src/m.py": "V = 'A'\n"}), RepoCandidate("B", edits={"src/m.py": "V = 'B'\n"})],
        test_cmd=[sys.executable, "-c", "pass"],
        generated_test_source="def test_s1():\n    assert True\n\ndef test_s2():\n    assert True\n",
        diff_gen_fn=lambda a, b: "def test_d1():\n    assert True\n",
        cegis_fn=cegis_fn, test_runner=_table_runner, enable_anti_hardcoding=False, language="python",
    )
    return res, calls


def test_p1_4_cegis_repair_regressing_a_passing_differential_test_is_rejected(tmp_path: Path):
    res, calls = _run_p1_4(tmp_path, "R_bad")
    assert res.differential["triggered"] is True and res.differential["scores"] == {"A": 1, "B": 0}
    assert calls == [["spec__test_s2"]]
    assert res.cegis["attempted"] is True and res.cegis["accepted"] is False
    assert res.cegis["reason"] == "rejected_regressed_1_passing_tests"
    assert res.cegis["base_passed"] == 2  # spec__test_s1 + differential test_d1
    assert res.chosen_name == "A" and res.chosen_edits == {"src/m.py": "V = 'A'\n"}
    assert res.valid_tests == 3  # s1, s2 and the valid differential test, counted once each


def test_p1_4_cegis_repair_keeping_differential_tests_is_accepted(tmp_path: Path):
    res, _ = _run_p1_4(tmp_path / "ok", "R_good")
    assert res.cegis["accepted"] is True and res.cegis["repaired_passed"] == 3
    assert res.chosen_name == "A_cegis"


# --------------------------------------------------------------------------------------------------
# P1-5: per-repo exception isolation + incremental atomic `--out` checkpoints
# --------------------------------------------------------------------------------------------------


def test_p1_5_live_repo_errors_are_isolated_and_out_is_checkpointed(tmp_path: Path, monkeypatch):
    out = tmp_path / "res" / "bench.json"
    seen_checkpoints: list[dict] = []
    ids = ["py_rate_limiter", "py_cron_window", "js_retry_backoff"]

    def fake_run_repo(fx, workdir, *, mode, live, generate_candidates):
        if out.exists():
            seen_checkpoints.append(json.loads(out.read_text(encoding="utf-8")))
        if fx.repo_id == "py_rate_limiter":
            raise urllib.error.URLError("timed out")
        if fx.repo_id == "py_cron_window":
            raise TimeoutError("read timed out")
        return {"repo": fx.repo_id, "language": fx.language, "chosen_name": "A", "chosen_hidden_ok": True,
                "oracle_hidden_ok": True, "anchor_hidden_ok": True, "reversal": False,
                "orig_repo_unmodified": True, "token_usage": ra.new_token_usage(), "total_wall_s": 0.1}

    monkeypatch.setattr(bm, "run_repo", fake_run_repo)
    result = bm.run_bench(mode="live", repos=ids, live=_live("http://127.0.0.1:9"), out_path=out)
    assert [r["repo"] for r in result["repos"]] == ids
    assert result["summary"]["errors"] == 2 and result["summary"]["chosen_hidden_pass"] == 1
    assert result["repos"][0]["error"].startswith("URLError") and "timed out" in result["repos"][0]["error"]
    assert result["repos"][1]["error"] == "TimeoutError: read timed out"
    # A checkpoint was on disk before repos 2 and 3 started, holding every finished repo.
    assert [[r["repo"] for r in c["repos"]] for c in seen_checkpoints] == [ids[:1], ids[:2]]
    assert all(c["complete"] is False for c in seen_checkpoints)
    final = json.loads(out.read_text(encoding="utf-8"))
    assert final["complete"] is True and [r["repo"] for r in final["repos"]] == ids
    assert final["summary"]["errors"] == 2
    assert sorted(p.name for p in out.parent.iterdir()) == ["bench.json"]  # no leftover temp files


def test_p1_5_offline_mode_still_propagates_exceptions(monkeypatch):
    monkeypatch.setattr(bm, "run_repo", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        bm.run_bench(mode="offline_deterministic", repos=["py_cron_window"])


def test_p1_5_cli_out_writes_atomically(tmp_path: Path):
    out = tmp_path / "cli.json"
    assert bm.main(["--repos", "py_cron_window", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"]["repos"] == 1 and [r["repo"] for r in data["repos"]] == ["py_cron_window"]
    assert data["complete"] is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cli.json"]


# --------------------------------------------------------------------------------------------------
# P2-1: /fn-proxy/apex-repo-verify forwards `language` and exposes language / adapter_status / token_usage
# --------------------------------------------------------------------------------------------------


def _post_proxy(port: int, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/fn-proxy/apex-repo-verify",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer test-apex-token"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_p2_1_proxy_forwards_language_and_exposes_adapter_fields(tmp_path: Path, monkeypatch):
    captured: list[dict] = []
    real = ra.verify_repo_candidates

    def spy(*a, **kw):
        captured.append(dict(kw))
        return real(*a, **kw)

    monkeypatch.setattr(ra, "verify_repo_candidates", spy)
    repo = _mini_repo(tmp_path)
    state = ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig(enable_apex_http=True, apex_auth_token="test-apex-token"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = {
        "repo_dir": str(repo), "issue": "set V", "test_cmd": [sys.executable, "-c", "pass"],
        "candidates": [{"name": "A", "edits": {"src/m.py": "V = 1\n"}}],
        "generated_test_source": "def test_v():\n    assert True\n",
        "enable_differential": False, "enable_cegis": False,
    }
    try:
        status, resp = _post_proxy(port, {**base, "language": "python"})
        assert status == 200
        assert captured[-1]["language"] == "python"
        assert resp["language"] == "python" and resp["adapter_status"] == "ok"
        assert set(resp["token_usage"]) >= {"prompt_tokens", "completion_tokens", "total_tokens", "llm_calls"}
        for key in ("chosen_name", "chosen_index", "chosen_edits", "chosen_public_ok", "reason",
                    "total_generated_tests", "valid_tests", "scores_by_name", "public_results", "differential",
                    "cegis", "wall_s"):
            assert key in resp, key
        # Without `language`, nothing is forwarded (adapter auto-detected) and the fields are still exposed.
        status, resp = _post_proxy(port, base)
        assert status == 200 and "language" not in captured[-1] and resp["language"] == "python"
        # Unknown / malformed language values are clean 400s.
        assert _post_proxy(port, {**base, "language": "cobol"})[0] == 400
        assert _post_proxy(port, {**base, "language": 3})[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_fast_worker_preserves_pythonpath(tmp_path: Path, monkeypatch) -> None:
    """Persistent isolated worker must forward parent PYTHONPATH so external pydeps (e.g. pytest) remain importable."""
    import os
    from fn_adapter import _fast_worker

    dep_dir = tmp_path / "ext_pydeps"
    dep_dir.mkdir()
    (dep_dir / "_flotris_probe_dep.py").write_text("VALUE = 42\n", encoding="utf-8")
    existing_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", str(dep_dir) + (os.pathsep + existing_pp if existing_pp else ""))
    # Force a fresh worker so it spawns with the updated environment.
    worker = _fast_worker._PersistentWorker()
    try:
        tfile = tmp_path / "test_probe.py"
        tsrc = "import _flotris_probe_dep\ndef test_dep():\n    assert _flotris_probe_dep.VALUE == 42\n"
        tfile.write_text(tsrc, encoding="utf-8")
        res = worker.run(
            {"kind": "pytest_unit", "cwd": str(tmp_path), "extra_path": [str(tmp_path)], "test_file": str(tfile), "test_source": tsrc},
            timeout_s=10.0,
        )
        assert res.get("status") == "done" and res.get("rc") == 0, res
    finally:
        worker.close()
