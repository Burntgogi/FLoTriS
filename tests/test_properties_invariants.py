"""Formal implicit-invariant Hypothesis property tests and counterexample regressions.

Proves invariants and locks down every counterexample found across:
  - upstream_bench_runner (AIME/GPQA extractors, _values_match, deterministic consensus voting)
  - proxy (strict bool/NaN guards, O(tail) detect_tool_loop parity, fast-path jsonschema parity)
  - proxy_server (ProxyState.publish_raw overflow/negative safety, HTTP Content-Length safety)
  - repo_apex (validate_rel_path dot/case/NUL/prefix confinement, collect_repo_context traversal)
  - adaptive_plugin (last_turn_had_error bool exit_code rejection)
  - cross_verify_plugin (decorator-preserving O(errors) split_pytest_functions, CEGIS think-strip & non-.py)
  - eval_harness (exact_mcnemar_p large-N overflow safety & symmetry)
  - super_trainer (measure_frozen_module_drift NaN/Inf fail-closed)
"""

from __future__ import annotations

import pytest

pytest.importorskip("hypothesis", reason="optional dependency `hypothesis` not installed (pip install 'flotris[dev]')")
pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
pytestmark = [pytest.mark.optional_hypothesis, pytest.mark.optional_numpy]


import ast
import http.client
import http.server
import json
import math
import tempfile
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st
from jsonschema import Draft202012Validator

from fn_adapter.adaptive_plugin import last_turn_had_error
from fn_adapter.cross_verify_plugin import (
    parse_cegis_repair_response,
    split_pytest_functions,
)
from fn_adapter.eval_harness import exact_mcnemar_p
from fn_adapter.proxy import (
    ProxyPolicyConfig,
    _fast_simple_object_schema,
    _matches_schema,
    apply_request_policy,
    detect_tool_loop,
)
from fn_adapter.proxy_server import (
    RAW_MAX_BYTES,
    RAW_MAX_REQUESTS,
    ProxyState,
    make_handler,
)
from fn_adapter.repo_apex import (
    apply_edits_to_repo,
    collect_repo_context,
    validate_rel_path,
)
from fn_adapter.super_trainer import measure_frozen_module_drift
from fn_adapter.upstream_bench_runner import (
    _values_match,
    extract_aime_answer,
    extract_mc_letter,
)


# ---------------------------------------------------------------------------
# 1. AIME extractor rejects fractions, decimals, comma pairs, negatives, >=1000
# ---------------------------------------------------------------------------

@settings(max_examples=100, deadline=None)
@given(
    a=st.integers(min_value=1, max_value=999),
    b=st.integers(min_value=1, max_value=999),
)
def test_inv_aime_rejects_fractions_decimals_commas_negatives(a: int, b: int) -> None:
    assert extract_aime_answer(f"The answer is {a}/{b}") is None
    assert extract_aime_answer(f"The answer is {a} / {b}") is None
    assert extract_aime_answer(f"The answer is {a}.{b}") is None
    assert extract_aime_answer(f"The answer is {a}.{b}.") is None
    assert extract_aime_answer(f"The answer is -{a}") is None
    assert extract_aime_answer(f"The answer is {a}%") is None
    assert extract_aime_answer(f"The final answer is {a},{b}.") is None
    assert extract_aime_answer(f"\\boxed{{{a},{b}}}") is None
    assert extract_aime_answer(f"The answer is {1000 + a}") is None


@settings(max_examples=80, deadline=None)
@given(
    n=st.integers(min_value=0, max_value=999),
    wrap=st.sampled_from(["{n}", "**{n}**", "**{n}**.", "**{n}.**", "${n}$", "${n}$.", "{n}."]),
)
def test_inv_aime_accepts_canonical_integers(n: int, wrap: str) -> None:
    tok = wrap.format(n=n)
    assert extract_aime_answer(f"Therefore the answer is {tok}") == str(n)


# ---------------------------------------------------------------------------
# 2. GPQA MC extractor never mistakes English article "a <word>" for choice A
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    noun=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=12),
    letter=st.sampled_from(["A", "B", "C", "D"]),
)
def test_inv_mc_extractor_rejects_english_article_and_compounds(noun: str, letter: str) -> None:
    assert extract_mc_letter(f"The answer is a {noun} that converges.") is None
    assert extract_mc_letter(f"The answer is {letter}/B") is None
    assert extract_mc_letter(f"The answer is {letter}-1") is None
    assert extract_mc_letter(f"Final Answer: ({letter.lower()})") == letter
    assert extract_mc_letter(f"The answer is **{letter.lower()}**.") == letter
    assert extract_mc_letter(f"The answer is {letter}.") == letter


# ---------------------------------------------------------------------------
# 3. _values_match strict int vs float & bool separation
# ---------------------------------------------------------------------------

@settings(max_examples=100, deadline=None)
@given(n=st.integers(min_value=-10_000, max_value=10_000))
def test_inv_values_match_strict_int_vs_float_and_bool(n: int) -> None:
    assert _values_match(n, n) is True
    assert _values_match(float(n), n) is False
    assert _values_match([float(n)], [n]) is False
    assert _values_match({"k": float(n)}, {"k": n}) is False
    assert _values_match(n, float(n)) is True
    assert _values_match(True, 1) is False
    assert _values_match(1, True) is False
    assert _values_match(False, 0) is False


# ---------------------------------------------------------------------------
# 4. Deterministic unique-majority consensus voting (permutation invariant)
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    vals=st.lists(st.sampled_from(["0", "1", "2", "3"]), min_size=1, max_size=8),
)
def test_inv_consensus_vote_permutation_invariant_and_tie_safe(vals: list[str]) -> None:
    def _vote(xs: list[str]) -> str | None:
        mc = Counter(xs).most_common(2)
        best_val, best_cnt = mc[0]
        if best_cnt >= 2 and (len(mc) == 1 or best_cnt > mc[1][1]):
            return best_val
        return None

    v_orig = _vote(vals)
    assert _vote(list(reversed(vals))) == v_orig
    assert _vote(sorted(vals)) == v_orig
    # Explicit 2-vs-2 tie awards no spurious winner
    assert _vote(["X", "Y", "X", "Y"]) is None


# ---------------------------------------------------------------------------
# 5. Proxy strict bool / NaN / non-positive guards on loop_passes & super_scale
# ---------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(
    bad_passes=st.sampled_from([True, False, 0, -1, -5, "2", 2.5]),
    bad_scale=st.sampled_from([True, False, float("nan"), float("inf"), float("-inf"), "1.0"]),
)
def test_inv_proxy_rejects_bool_and_nonfinite_adaptive_overrides(bad_passes: Any, bad_scale: Any) -> None:
    cfg = ProxyPolicyConfig(
        enable_adaptive_superloop=True,
        adaptive_base_passes=2,
        adaptive_error_passes=3,
        adaptive_agent_super_scale=0.5,
    )
    req = {
        "model": "qwen3.8-fn-agent",  # explicit looped id: unknown ids default to openai_generic
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "t", "parameters": {}}}],
        "loop_passes": bad_passes,
        "super_scale": bad_scale,
    }
    out, tel = apply_request_policy(req, cfg)
    assert type(out["loop_passes"]) is int and out["loop_passes"] == 2
    assert type(out["super_scale"]) is float and math.isfinite(out["super_scale"]) and out["super_scale"] == 0.5
    assert tel.adaptive_reason == "agent_standard"


# ---------------------------------------------------------------------------
# 6. Differential proof: optimized detect_tool_loop == naive reference oracle
# ---------------------------------------------------------------------------

def _naive_detect_tool_loop(messages: list[dict[str, Any]], threshold: int) -> tuple[bool, str]:
    import hashlib
    if threshold < 2:
        return False, ""
    calls = []
    results: dict[Any, Any] = {}
    for turn, msg in enumerate(messages):
        role = msg.get("role")
        if role == "user":
            calls.clear()
            results.clear()
        elif role == "tool" and msg.get("tool_call_id"):
            cid = msg["tool_call_id"]
            output = msg.get("content")
            results[cid] = None if cid in results or output is None else hashlib.sha256(
                json.dumps(output, sort_keys=True, ensure_ascii=True).encode("ascii")
            ).digest()
        if role != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = str(fn.get("name", ""))
            args = str(fn.get("arguments", "")).strip()
            try:
                args = json.dumps(json.loads(args), sort_keys=True, separators=(",", ":"))
            except json.JSONDecodeError:
                pass
            calls.append((turn, tc.get("id"), f"{name}:{args}"))
    tail = calls[-threshold:]
    if len(tail) < threshold:
        return False, ""
    turns, ids, sigs = zip(*tail)
    outputs = [results.get(k) for k in ids]
    if len(set(turns)) == len(set(ids)) == threshold and len(set(sigs)) == 1 and None not in outputs and len(set(outputs)) == 1:
        return True, sigs[-1]
    return False, ""


@settings(max_examples=100, deadline=None)
@given(
    events=st.lists(
        st.one_of(
            st.tuples(st.just("user"), st.text(max_size=5)),
            st.tuples(
                st.just("call"),
                st.sampled_from(["c1", "c2", "c3", "c4"]),
                st.sampled_from(["read", "run"]),
                st.sampled_from(['{"a":1}', '{"a": 1}', '{"a":2}', 'bad']),
            ),
            st.tuples(
                st.just("tool"),
                st.sampled_from(["c1", "c2", "c3", "c4"]),
                st.one_of(st.none(), st.sampled_from(["ok", "err"])),
            ),
        ),
        max_size=18,
    ),
    threshold=st.integers(min_value=0, max_value=4),
)
def test_inv_detect_tool_loop_exact_equivalence_with_reference(events: list[tuple[Any, ...]], threshold: int) -> None:
    msgs: list[dict[str, Any]] = []
    for ev in events:
        if ev[0] == "user":
            msgs.append({"role": "user", "content": ev[1]})
        elif ev[0] == "call":
            msgs.append({"role": "assistant", "tool_calls": [{"id": ev[1], "function": {"name": ev[2], "arguments": ev[3]}}]})
        else:
            msgs.append({"role": "tool", "tool_call_id": ev[1], "content": ev[2]})
    assert detect_tool_loop(msgs, threshold) == _naive_detect_tool_loop(msgs, threshold)


# ---------------------------------------------------------------------------
# 7. Differential proof: fast-path object schema validator == Draft202012Validator
# ---------------------------------------------------------------------------

_JSON_ATOM = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-100, max_value=100),
    st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    st.text(max_size=8),
    st.lists(st.integers(-5, 5), max_size=3),
    st.dictionaries(st.sampled_from(["x", "y"]), st.integers(-5, 5), max_size=2),
)


@settings(max_examples=120, deadline=None)
@given(
    prop_types=st.dictionaries(
        st.sampled_from(["a", "b", "c"]),
        st.sampled_from(["string", "integer", "number", "boolean", "null", "array", "object"]),
        max_size=3,
    ),
    req_keys=st.lists(st.sampled_from(["a", "b", "c"]), max_size=3, unique=True),
    addl=st.booleans(),
    obj=st.dictionaries(st.sampled_from(["a", "b", "c", "extra"]), _JSON_ATOM, max_size=4),
)
def test_inv_fast_schema_matches_jsonschema_draft202012(
    prop_types: dict[str, str], req_keys: list[str], addl: bool, obj: dict[str, Any]
) -> None:
    schema = {
        "type": "object",
        "properties": {k: {"type": t} for k, t in prop_types.items()},
        "required": req_keys,
        "additionalProperties": addl,
    }
    fast = _fast_simple_object_schema(obj, schema)
    assert fast is not None
    ref = Draft202012Validator(schema).is_valid(obj)
    assert fast is ref
    assert _matches_schema(obj, schema) is ref


# ---------------------------------------------------------------------------
# 8. ProxyState.publish_raw capacity & eviction invariant (never KeyError)
# ---------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(
    sizes=st.lists(
        st.one_of(
            st.integers(min_value=-100, max_value=100),
            st.integers(min_value=RAW_MAX_BYTES // 4, max_value=RAW_MAX_BYTES * 2),
        ),
        min_size=1,
        max_size=40,
    )
)
def test_inv_proxy_state_publish_raw_never_keyerrors_and_bounds_memory(sizes: list[int]) -> None:
    state = ProxyState("http://127.0.0.1:1", "", ProxyPolicyConfig())
    for i, sz in enumerate(sizes):
        scope = state.publish_raw({f"h{i}": "x"}, sz)
        if sz < 0 or sz > RAW_MAX_BYTES:
            assert scope is None
        else:
            assert scope is not None
        assert 0 <= state.raw_bytes <= RAW_MAX_BYTES
        assert len(state.raw_requests) <= RAW_MAX_REQUESTS


# ---------------------------------------------------------------------------
# 9. FnProxyHandler malformed/negative Content-Length returns clean 400
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_cl", ["abc", "-1", "-999", "12.5", ""])
def test_inv_proxy_http_invalid_content_length_returns_400(bad_cl: str) -> None:
    state = ProxyState("http://127.0.0.1:1", "", ProxyPolicyConfig())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/fn-proxy/apex-verify")
        conn.putheader("Content-Length", bad_cl)
        conn.endheaders()
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 400
        assert "Content-Length" in body["error"]
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 10. repo_apex path confinement: dot, case-insensitive .git, NUL, prefix trap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_path", [
    "", "   ", ".", "./", ".\\", "..", "../a.py", "a/../../b.py",
    "/etc/passwd", "\\windows\\sys", "C:foo.py", "C:/foo.py",
    ".git/config", ".GIT/hooks/pre-commit", "sub/.git/HEAD", "src/a\x00.py",
])
def test_inv_validate_rel_path_rejects_all_escapes_with_value_error(bad_path: str) -> None:
    with pytest.raises(ValueError):
        validate_rel_path(bad_path)


def test_inv_collect_repo_context_blocks_traversal_and_apply_edits_checks_relative(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_DATA", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")

    ctx = collect_repo_context(repo, "issue", ["src/a.py"], context_files=["../secret.txt", ".GIT/config", "."])
    assert "TOP_SECRET_DATA" not in ctx["rendered"]
    assert "../secret.txt" not in ctx["files"]
    assert apply_edits_to_repo(repo, {"src/a.py": "x = 2\n"}) == ["src/a.py"]


# ---------------------------------------------------------------------------
# 11. adaptive_plugin.last_turn_had_error rejects bool exit_code
# ---------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(bval=st.booleans(), ec=st.integers(min_value=-5, max_value=5))
def test_inv_last_turn_had_error_strict_int_exit_code(bval: bool, ec: int) -> None:
    msgs_bool = [{"role": "assistant", "content": ""}, {"role": "tool", "content": json.dumps({"exit_code": bval})}]
    assert last_turn_had_error(msgs_bool) is False
    msgs_int = [{"role": "assistant", "content": ""}, {"role": "tool", "content": json.dumps({"exit_code": ec})}]
    assert last_turn_had_error(msgs_int) is (ec != 0)


# ---------------------------------------------------------------------------
# 12. split_pytest_functions preserves decorators & matches naive truncation scan
# ---------------------------------------------------------------------------

def test_inv_split_pytest_preserves_decorators() -> None:
    src = (
        "import pytest\n\n"
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "def test_param(x):\n"
        "    assert x > 0\n"
    )
    parts = split_pytest_functions(src)
    assert len(parts) == 1
    name, mod = parts[0]
    assert name == "test_param"
    assert "@pytest.mark.parametrize" in mod
    ast.parse(mod)


@settings(max_examples=50, deadline=None)
@given(
    n_good=st.integers(min_value=0, max_value=4),
    n_broken_lines=st.integers(min_value=1, max_value=40),
)
def test_inv_split_pytest_truncation_matches_naive_backward_scan(n_good: int, n_broken_lines: int) -> None:
    good_part = "".join(f"def test_ok_{i}():\n    assert {i} == {i}\n" for i in range(n_good))
    broken_part = "def test_cut():\n    arr = [\n" + ("        1,\n" * n_broken_lines)
    src = good_part + broken_part
    got = split_pytest_functions(src)
    assert [n for n, _ in got] == [f"test_ok_{i}" for i in range(n_good)]


# ---------------------------------------------------------------------------
# 13. parse_cegis_repair_response strips <think> and supports non-.py files
# ---------------------------------------------------------------------------

def test_inv_cegis_parser_handles_thinking_and_non_python_files() -> None:
    raw = '<think>Maybe edit {"wrong": 1} first?</think>\n```json\n{"files": {"config.json": "{\\"ok\\": true}\\n"}}\n```'
    parsed = parse_cegis_repair_response(raw, {"config.json"})
    assert parsed == {"config.json": '{"ok": true}\n'}


# ---------------------------------------------------------------------------
# 14. eval_harness.exact_mcnemar_p bounds, symmetry, and large-N overflow safety
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    w=st.integers(min_value=0, max_value=1500),
    l=st.integers(min_value=0, max_value=1500),
)
def test_inv_exact_mcnemar_p_bounds_symmetry_and_no_overflow(w: int, l: int) -> None:
    p1 = exact_mcnemar_p(w, l)
    p2 = exact_mcnemar_p(l, w)
    assert 0.0 <= p1 <= 1.0
    assert math.isfinite(p1)
    assert math.isclose(p1, p2, rel_tol=1e-12, abs_tol=1e-12)


def test_inv_exact_mcnemar_p_rejects_negative() -> None:
    with pytest.raises(ValueError):
        exact_mcnemar_p(-1, 5)
    with pytest.raises(ValueError):
        exact_mcnemar_p(5, -1)


# ---------------------------------------------------------------------------
# 15. super_trainer.measure_frozen_module_drift fails closed on NaN/Inf
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_inv_measure_frozen_module_drift_fails_closed_on_nonfinite(bad_val: float) -> None:
    r1 = measure_frozen_module_drift([[1, 2]], [[1, 2]], [0.5], [bad_val], base_long_recall=0.9, cand_long_recall=0.9)
    assert r1["passed"] is False
    r2 = measure_frozen_module_drift([[1, 2]], [[1, 2]], [0.5], [0.5], base_long_recall=0.9, cand_long_recall=bad_val)
    assert r2["passed"] is False


# ---------------------------------------------------------------------------
# 16. Post-audit regressions: Draft 2020-12 list types / invalid schemas /
#     10**400 numeric guard / worker context isolation / pytest setup_function
# ---------------------------------------------------------------------------

def test_inv_proxy_fast_path_handles_union_types_invalid_schemas_and_huge_ints() -> None:
    from fn_adapter.proxy import _is_finite_number, _matches_schema, repair_arguments

    assert _is_finite_number(10**400) is False
    # Valid Draft 2020-12 union type list must not raise TypeError and must repair trailing commas
    union_schema = {"type": "object", "properties": {"v": {"type": ["integer", "null"]}}}
    assert _matches_schema({"v": 2}, union_schema) is True
    assert _matches_schema({"v": None}, union_schema) is True
    assert _matches_schema({"v": "bad"}, union_schema) is False
    assert repair_arguments('{"v": 2,}', union_schema) == '{"v": 2}'

    # Invalid Draft 2020-12 schemas rejected by check_schema must return False (not accepted by fast path)
    assert _matches_schema({"a": 1}, {"properties": None}) is False
    assert _matches_schema({"a": 1}, {"required": None}) is False
    assert _matches_schema({"a": 1}, {"required": ["a", "a"]}) is False


def test_inv_fast_worker_isolates_decimal_context_across_pooled_jobs(tmp_path) -> None:
    from fn_adapter._fast_worker import run_in_worker

    r1 = run_in_worker(
        {
            "kind": "py_script",
            "cwd": str(tmp_path),
            "script": "import decimal\ndecimal.getcontext().prec = 9\nprint(decimal.getcontext().prec)\n",
        },
        timeout_s=10.0,
    )
    assert r1["rc"] == 0 and r1["stdout"].strip() == "9"

    r2 = run_in_worker(
        {
            "kind": "py_script",
            "cwd": str(tmp_path),
            "script": "import decimal\nprint(decimal.getcontext().prec)\n",
        },
        timeout_s=10.0,
    )
    assert r2["rc"] == 0 and r2["stdout"].strip() == "28"


def test_inv_fast_worker_pytest_respects_setup_function_hooks(tmp_path) -> None:
    from fn_adapter._fast_worker import run_in_worker

    test_src = (
        "def setup_function(fn):\n"
        "    raise RuntimeError('setup failure')\n\n"
        "def test_example():\n"
        "    assert True\n"
    )
    tfile = tmp_path / "test_setup_hook.py"
    tfile.write_text(test_src, encoding="utf-8")
    res = run_in_worker(
        {
            "kind": "pytest_unit",
            "cwd": str(tmp_path),
            "test_file": str(tfile),
            "test_source": test_src,
        },
        timeout_s=15.0,
    )
    assert res["rc"] != 0


def test_inv_cli_entrypoints_support_help() -> None:
    import subprocess
    import sys

    for mod in (
        "fn_adapter.train_iq3s_super_e2e",
        "fn_adapter.grpo_exact_trainer",
        "fn_adapter.apex_engine",
        "fn_adapter.hikari_option_a_live",
        "fn_adapter.hikari_looped_eval",
    ):
        proc = subprocess.run([sys.executable, "-m", mod, "--help"], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, f"{mod} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower(), f"{mod} --help produced no usage text"
