"""Generalized Hypothesis property tests encoding EVERY historical bug fixed in git history.

Commit coverage:
  - 0b81302: Parent-verified LCB grader (early sys.exit guard, infra_error decode guard),
             float tolerance vs strict int, manifest/task_id alignment guard, stratified40 quotas,
             AIME/GPQA extractor thinking-strip & fraction rejection.
  - c48dead: Large payload functional LCB grading (avoids E2BIG), Strict Pareto CEGIS gate.
  - ecc4df1: Unanimous-failure clean spec assertion filter (rejects broken-test markers).
  - c7b9e5a: LiveCodeBench JSONL loader via hf_hub_download with blank lines & task_id fallback.
  - 5d68f3b: Proxy compaction tail=0 safety, narrow JSON argument repair, HumanEval program assembly.
"""

from __future__ import annotations

import pytest

pytest.importorskip("hypothesis", reason="optional dependency `hypothesis` not installed (pip install 'flotris[dev]')")
pytestmark = [pytest.mark.optional_hypothesis]


import base64
import json
import math
import tempfile
import zlib
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from fn_adapter.cross_verify_plugin import (
    TestOutcome,
    evaluate_pareto_cegis_acceptance,
)
from fn_adapter.proxy import (
    compact_tool_content,
    repair_arguments,
)
from fn_adapter.repo_apex import (
    _UNANIMOUS_BROKEN_TEST_MARKERS,
    _UNANIMOUS_SPEC_ASSERT_MARKERS,
    is_clean_spec_assertion_failure,
)
from fn_adapter.upstream_bench_runner import (
    _decode_lcb_tests_checked,
    _float_tokens_match,
    _validate_or_write_manifest,
    _values_match,
    assemble_humaneval_program,
    extract_aime_answer,
    extract_mc_letter,
    grade_livecodebench_item,
    grade_livecodebench_report,
    load_completed_indices,
    load_suite_items,
    select_stratified_lcb_items,
    strip_thinking,
)


# ---------------------------------------------------------------------------
# 1. Commit 0b81302: Parent-verified LCB grader rejects early sys.exit(code)
# ---------------------------------------------------------------------------

@settings(max_examples=12, deadline=None)
@given(exit_code=st.integers(min_value=-2, max_value=5))
def test_hist_0b81302_lcb_functional_early_exit_never_passes(exit_code: int) -> None:
    item = {
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([{"input": "1", "output": "2", "testtype": "functional"}]),
        "private_test_cases": [],
    }
    resp = f"```python\nimport sys\ndef solve(x):\n    sys.exit({exit_code})\n```"
    ok, err = grade_livecodebench_item(item, resp, timeout_s=5.0)
    assert ok is False
    if exit_code == 0:
        assert "no_result_file" in err


# ---------------------------------------------------------------------------
# 2. Commit 0b81302: Float tolerance ONLY for real floats, strict for ints
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    n=st.integers(min_value=-100_000, max_value=100_000),
    eps=st.floats(min_value=1e-7, max_value=1e-2, allow_nan=False, allow_infinity=False),
)
def test_hist_0b81302_float_tolerance_strict_on_int_tokens(n: int, eps: float) -> None:
    assert _float_tokens_match(f"{n + eps:.9f}", str(n)) is False
    assert _values_match(float(n), n) is False


@settings(max_examples=80, deadline=None)
@given(
    x=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    frac=st.floats(min_value=-5e-7, max_value=5e-7, allow_nan=False, allow_infinity=False),
)
def test_hist_0b81302_float_tolerance_accepts_close_floats_and_rejects_nonfinite(x: float, frac: float) -> None:
    delta = frac * max(1.0, abs(x))
    assert _values_match(x + delta, x, rel_tol=1e-6, abs_tol=1e-6) is True
    assert _values_match(float("nan"), x) is False
    assert _values_match(float("inf"), x) is False
    assert _values_match(x, float("nan")) is False
    assert _values_match(float("inf"), float("inf")) is False


# ---------------------------------------------------------------------------
# 3. Commit 0b81302: Corrupted LCB payloads return decode_ok=False & infra_error
# ---------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(
    cases=st.lists(
        st.fixed_dictionaries({
            "input": st.text(alphabet="0123456789 \n", max_size=20),
            "output": st.text(alphabet="0123456789 \n", max_size=20),
            "testtype": st.sampled_from(["stdin", "functional"]),
        }),
        min_size=1,
        max_size=5,
    ),
    use_zlib=st.booleans(),
)
def test_hist_0b81302_lcb_decode_roundtrip(cases: list[dict[str, str]], use_zlib: bool) -> None:
    raw = json.dumps(cases)
    payload = base64.b64encode(zlib.compress(raw.encode("utf-8"))).decode("ascii") if use_zlib else raw
    decoded, ok = _decode_lcb_tests_checked(payload)
    assert ok is True
    assert decoded == cases


@settings(max_examples=50, deadline=None)
@given(
    garbage=st.text(min_size=1, max_size=60).filter(
        lambda s: s.strip() not in ("", "[]") and not s.strip().startswith("[")
    )
)
def test_hist_0b81302_lcb_corrupted_payload_never_passes_silently(garbage: str) -> None:
    # Filter out accidental valid zlib+b64
    _, ok_dec = _decode_lcb_tests_checked(garbage)
    if ok_dec:
        return
    item = {
        "public_test_cases": json.dumps([{"input": "", "output": "1", "testtype": "stdin"}]),
        "private_test_cases": garbage,
    }
    ok, err = grade_livecodebench_item(item, "```python\nprint(1)\n```")
    assert ok is False
    assert err == "infra_error:private_decode_failed"


# ---------------------------------------------------------------------------
# 4. Commit 0b81302: Checkpoint task_id guard & manifest SHA-256 lock
# ---------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(
    ids=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=2, max_size=12),
        min_size=2,
        max_size=10,
        unique=True,
    ),
    bad_idx=st.data(),
)
def test_hist_0b81302_checkpoint_and_manifest_reject_task_id_mismatch(ids: list[str], bad_idx: st.DataObject) -> None:
    items = [{"i": i, "task_id": tid} for i, tid in enumerate(ids)]
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        _validate_or_write_manifest(out_dir, "livecodebench", items, lcb_sample="head", seed=42, base_url="http://x", model="m")
        # Identical items succeed
        _validate_or_write_manifest(out_dir, "livecodebench", items, lcb_sample="head", seed=42, base_url="http://x", model="m")
        # Reversed / mutated task_id order raises ValueError
        swapped = [{"i": i, "task_id": tid} for i, tid in enumerate(reversed(ids))]
        with pytest.raises(ValueError, match="Manifest mismatch"):
            _validate_or_write_manifest(out_dir, "livecodebench", swapped, lcb_sample="head", seed=42, base_url="http://x", model="m")

        # Checkpoint file with one corrupted line and one mismatched task_id
        jpath = out_dir / "run.jsonl"
        k = bad_idx.draw(st.integers(min_value=0, max_value=len(ids) - 1))
        jpath.write_text(
            "{truncated_line\n" + json.dumps({"i": k, "task_id": ids[k] + "_WRONG", "passed": True}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Checkpoint task_id mismatch"):
            load_completed_indices(jpath, expected_items=items)


# ---------------------------------------------------------------------------
# 5. Commit 0b81302: Stratified LCB sampling invariants
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_hist_0b81302_stratified_lcb_sampling_invariants(seed: int) -> None:
    items = [{"i": i, "task_id": f"head_{i}", "platform": "atcoder", "difficulty": "easy"} for i in range(40)]
    idx = 40
    for plat, diff, cnt in [
        ("atcoder", "easy", 8), ("atcoder", "medium", 10), ("atcoder", "hard", 20),
        ("leetcode", "easy", 10), ("leetcode", "medium", 14), ("leetcode", "hard", 12),
    ]:
        for _ in range(cnt):
            items.append({"i": idx, "task_id": f"{plat}_{diff}_{idx}", "platform": plat, "difficulty": diff})
            idx += 1

    s1 = select_stratified_lcb_items(items, skip_head=40, seed=seed)
    s2 = select_stratified_lcb_items(items, skip_head=40, seed=seed)
    assert s1 == s2  # determinism
    assert len(s1) == 40
    assert [it["i"] for it in s1] == list(range(40))
    orig_is = [it["orig_i"] for it in s1]
    assert orig_is == sorted(orig_is) and all(o >= 40 for o in orig_is)
    assert len({it["task_id"] for it in s1}) == 40


# ---------------------------------------------------------------------------
# 6. Commit 0b81302: AIME / GPQA extractors strip thinking & normalize canonically
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    decoy=st.integers(min_value=0, max_value=999),
    ans=st.integers(min_value=0, max_value=999),
    pad_zeros=st.integers(min_value=0, max_value=2),
    letter=st.sampled_from(["A", "B", "C", "D"]),
)
def test_hist_0b81302_extractors_ignore_think_and_canonicalize(decoy: int, ans: int, pad_zeros: int, letter: str) -> None:
    padded = ("0" * pad_zeros + str(ans))[-3:] if pad_zeros and ans < 100 else str(ans)
    txt = f"<think>Could be \\boxed{{{decoy}}} or {decoy}</think>\nTherefore \\boxed{{{padded}}}."
    assert extract_aime_answer(txt) == str(ans)
    assert extract_aime_answer(f"<think>truncated \\boxed{{{ans}}}") is None
    assert strip_thinking(f"<think>{decoy}</think>\nfinal") == "final"

    mc_txt = f"<think>Maybe \\boxed{{A}} or \\boxed{{B}}</think>\nFinal choice: \\boxed{{{letter.lower()}}}."
    assert extract_mc_letter(mc_txt) == letter


# ---------------------------------------------------------------------------
# 7. Commit c48dead: Large payload functional LCB & Strict Pareto CEGIS gate
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    base=st.frozensets(st.sampled_from([f"t{i}" for i in range(10)])),
    repaired=st.frozensets(st.sampled_from([f"t{i}" for i in range(10)])),
    pub_ok=st.booleans(),
)
def test_hist_c48dead_pareto_cegis_strict_superset_iff(
    base: frozenset[str], repaired: frozenset[str], pub_ok: bool
) -> None:
    accepted, _ = evaluate_pareto_cegis_acceptance(base, repaired, repaired_public_ok=pub_ok)
    expected = pub_ok and (base < repaired)
    assert accepted is expected


def test_hist_c48dead_large_functional_payload_avoids_e2big() -> None:
    arr = [1] * 60_000
    item = {
        "metadata": json.dumps({"func_name": "total"}),
        "public_test_cases": json.dumps([{"input": json.dumps(arr), "output": str(len(arr)), "testtype": "functional"}]),
        "private_test_cases": [],
    }
    rep = grade_livecodebench_report(item, "```python\ndef total(xs): return sum(xs)\n```", timeout_s=10.0)
    assert rep["passed_count"] == 1 and rep["total_count"] == 1


# ---------------------------------------------------------------------------
# 8. Commit ecc4df1: Unanimous-failure clean spec assertion filter
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    passed=st.booleans(),
    broken=st.one_of(st.none(), st.sampled_from(_UNANIMOUS_BROKEN_TEST_MARKERS)),
    spec_mark=st.one_of(st.none(), st.sampled_from(_UNANIMOUS_SPEC_ASSERT_MARKERS)),
    noise=st.text(alphabet="abcdef012345 \n:", max_size=40),
)
def test_hist_ecc4df1_clean_spec_assertion_filter_characterization(
    passed: bool, broken: str | None, spec_mark: str | None, noise: str
) -> None:
    tb = f"{noise}\n{broken or ''}\n{spec_mark or ''}"
    out = TestOutcome("t", passed, tb, "def t(): pass")
    got = is_clean_spec_assertion_failure(out)
    expected = (not passed) and (broken is None) and (spec_mark is not None)
    assert got is expected


# ---------------------------------------------------------------------------
# 9. Commit c7b9e5a: LiveCodeBench JSONL direct loader
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    n_items=st.integers(min_value=1, max_value=12),
    limit=st.integers(min_value=0, max_value=15),
)
def test_hist_c7b9e5a_lcb_jsonl_loader_handles_blanks_and_limit(n_items: int, limit: int) -> None:
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test6.jsonl"
        lines = []
        for i in range(n_items):
            if i % 2 == 0:
                lines.append("")
            row = {"question_id": f"q_{i}" if i % 3 else "", "question_content": f"prob {i}"}
            lines.append(json.dumps(row))
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        import sys
        import types

        fake_hf = types.SimpleNamespace(hf_hub_download=lambda *args, **kwargs: str(p))
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            loaded = load_suite_items("livecodebench", limit=limit)
        want_n = min(n_items, limit) if limit > 0 else n_items
        assert len(loaded) == want_n
        for item in loaded:
            assert item["task_id"]


# ---------------------------------------------------------------------------
# 10. Commit 5d68f3b: Compaction non-inflation, argument repair idempotence, HE assembly
# ---------------------------------------------------------------------------

@settings(max_examples=80, deadline=None)
@given(
    text=st.text(min_size=0, max_size=1500),
    max_chars=st.integers(min_value=0, max_value=800),
    head_chars=st.integers(min_value=0, max_value=400),
    tail_chars=st.integers(min_value=0, max_value=400),
)
def test_hist_5d68f3b_compact_tool_content_never_inflates(
    text: str, max_chars: int, head_chars: int, tail_chars: int
) -> None:
    res, saved, handle = compact_tool_content(
        text, max_chars=max_chars, head_chars=head_chars, tail_chars=tail_chars
    )
    assert len(res) <= len(text)
    assert saved == len(text) - len(res) >= 0
    assert (handle is None) == (saved == 0)


@settings(max_examples=60, deadline=None)
@given(
    key=st.text(alphabet="abcdef_", min_size=1, max_size=8),
    val=st.text(max_size=30),
    fenced=st.booleans(),
)
def test_hist_5d68f3b_repair_arguments_sound_and_idempotent(key: str, val: str, fenced: bool) -> None:
    raw_json = json.dumps({key: val})
    broken = raw_json[:-1] + ",}"
    if fenced:
        broken = f"```json\n{broken}\n```"
    fixed = repair_arguments(broken)
    assert json.loads(fixed) == {key: val}
    assert repair_arguments(fixed) == fixed


@settings(max_examples=30, deadline=None)
@given(const=st.integers(min_value=-1000, max_value=1000), body_only=st.booleans())
def test_hist_5d68f3b_humaneval_assembly_compiles_valid_python(const: int, body_only: bool) -> None:
    prompt = "def fn(x: int) -> int:\n    '''Return x + const.'''\n"
    if body_only:
        resp = f"```python\n    return x + {const}\n```"
    else:
        resp = f"```python\ndef fn(x: int) -> int:\n    return x + {const}\n```"
    prog = assemble_humaneval_program(prompt, resp, "fn")
    ns: dict[str, object] = {}
    exec(compile(prog, "<he>", "exec"), ns)
    assert ns["fn"](5) == 5 + const  # type: ignore[operator]
