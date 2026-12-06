"""Unit & property tests for `upstream_bench_runner.py` (graders, extractors, checkpoint resume)."""

from __future__ import annotations

import json
from pathlib import Path

from fn_adapter.upstream_bench_runner import (
    assemble_humaneval_program,
    extract_aime_answer,
    extract_mc_letter,
    grade_humaneval_item,
    load_completed_indices,
    strip_thinking,
)


def test_humaneval_assembler_handles_full_def_and_body_only_and_thinking():
    prompt = "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    \"\"\"Add 1.\"\"\"\n"
    test_code = "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n    assert candidate([]) == []\n"

    # Full function inside fenced block after </think>
    resp_full = "<think>easy</think>\n```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```"
    ok, err = grade_humaneval_item(prompt, test_code, "add_one", resp_full)
    assert ok, err

    # Body-only response (including multiline indented canonical_solution with leading newlines)
    resp_body = "\n\n    out = [x + 1 for x in xs]\n    return out\n"
    ok2, err2 = grade_humaneval_item(prompt, test_code, "add_one", resp_body)
    assert ok2, err2

    resp_fenced_body = "```python\n    out = []\n    for x in xs:\n        out.append(x + 1)\n    return out\n```"
    ok2b, err2b = grade_humaneval_item(prompt, test_code, "add_one", resp_fenced_body)
    assert ok2b, err2b

    # Wrong code fails cleanly
    resp_bad = "```python\ndef add_one(xs):\n    return xs\n```"
    ok3, _ = grade_humaneval_item(prompt, test_code, "add_one", resp_bad)
    assert not ok3


def test_aime_and_gpqa_extractors_ignore_thinking_scratchpad():
    aime_txt = "<think>maybe 123? no 456</think>\nTherefore the final value is \\boxed{042}."
    assert extract_aime_answer(aime_txt) == "42"
    assert extract_aime_answer("The answer is **789**.") == "789"

    gpqa_txt = "<think>Could be A or C...</think>\nHence the correct choice is \\boxed{D}."
    assert extract_mc_letter(gpqa_txt) == "D"
    assert extract_mc_letter("Final Answer: (b)") == "B"
    assert strip_thinking("<think>abc</think>\nhello") == "hello"


def test_checkpoint_resume_skips_corrupted_lines_and_preserves_done(tmp_path: Path):
    p = tmp_path / "humaneval_direct__T1.jsonl"
    p.write_text(
        json.dumps({"i": 0, "passed": True, "tokens": 100}) + "\n"
        + "{truncated_json\n"
        + json.dumps({"i": 3, "passed": False, "tokens": 120}) + "\n",
        encoding="utf-8",
    )
    done = load_completed_indices(p)
    assert set(done.keys()) == {0, 3}
    assert done[0]["passed"] is True and done[3]["passed"] is False


def test_grade_livecodebench_large_functional_input_avoids_e2big():
    import json
    from fn_adapter.upstream_bench_runner import grade_livecodebench_item

    # >300 KB JSON array input (would fail with Errno 7 E2BIG under `python -c` argv passing)
    big_arr = [1] * 80_000
    inp_str = json.dumps(big_arr)
    assert len(inp_str) > 200_000
    item = {
        "metadata": json.dumps({"func_name": "total"}),
        "public_test_cases": json.dumps([
            {"input": inp_str, "output": str(len(big_arr)), "testtype": "functional"},
        ]),
        "private_test_cases": [],
    }
    resp = "```python\nclass Solution:\n    def total(self, nums):\n        return sum(nums)\n```"
    ok, err = grade_livecodebench_item(item, resp, timeout_s=10.0)
    assert ok is True, f"unexpected error: {err}"


def test_grade_livecodebench_float_tolerance_and_strict_int():
    import json
    from fn_adapter.upstream_bench_runner import grade_livecodebench_item

    # Real float output tolerance (like abc392_d: 1/13)
    float_item = {
        "public_test_cases": json.dumps([
            {"input": "", "output": "0.076923076923\n", "testtype": "stdin"},
        ]),
        "private_test_cases": [],
    }
    ok, err = grade_livecodebench_item(float_item, "```python\nprint(f'{1/13:.15f}')\n```")
    assert ok is True, err

    # Integer output remains strictly exact
    int_item = {
        "public_test_cases": json.dumps([
            {"input": "", "output": "42\n", "testtype": "stdin"},
        ]),
        "private_test_cases": [],
    }
    ok2, _ = grade_livecodebench_item(int_item, "```python\nprint(42.0000001)\n```")
    assert ok2 is False


def test_grade_livecodebench_parent_guards_early_exit_and_infra_errors():
    import json
    from fn_adapter.upstream_bench_runner import grade_livecodebench_item

    # Early sys.exit(0) inside candidate code must NOT falsely pass functional check!
    fn_item = {
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([{"input": "1", "output": "2", "testtype": "functional"}]),
        "private_test_cases": [],
    }
    ok, err = grade_livecodebench_item(fn_item, "```python\nimport sys\ndef solve(x):\n    sys.exit(0)\n```")
    assert ok is False
    assert "no_result_file" in err

    # Corrupted private payload must fail with infra_error instead of silently passing on public only
    bad_priv = {
        "public_test_cases": json.dumps([{"input": "", "output": "1", "testtype": "stdin"}]),
        "private_test_cases": "NOT_VALID_ZLIB_OR_JSON!!!",
    }
    ok_p, err_p = grade_livecodebench_item(bad_priv, "```python\nprint(1)\n```")
    assert ok_p is False
    assert "infra_error:private_decode_failed" in err_p

    # Functional test missing func_name must fail with infra_error
    no_fn = {
        "metadata": "{}",
        "public_test_cases": json.dumps([{"input": "1", "output": "2", "testtype": "functional"}]),
        "private_test_cases": [],
    }
    ok_f, err_f = grade_livecodebench_item(no_fn, "```python\nprint(2)\n```")
    assert ok_f is False
    assert "infra_error:missing_func_name" in err_f


def test_extract_aime_rejects_fraction_and_unclosed_think():
    from fn_adapter.upstream_bench_runner import extract_aime_answer

    assert extract_aime_answer("Therefore \\boxed{1/2}.") is None
    assert extract_aime_answer("<think>still reasoning 123") is None
    assert extract_aime_answer("<think>reasoning</think>\nFinal: \\boxed{042}") == "42"
    assert extract_aime_answer("The final answer is **999**.") == "999"


def test_checkpoint_mismatch_raises_value_error(tmp_path: Path):
    import pytest
    from fn_adapter.upstream_bench_runner import load_completed_indices

    p = tmp_path / "livecodebench__T3_cd.jsonl"
    p.write_text('{"i": 0, "task_id": "abc387_b", "passed": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint task_id mismatch"):
        load_completed_indices(p, expected_items=[{"i": 0, "task_id": "1873_A"}])


def test_select_stratified_lcb_items_quotas():
    from collections import Counter
    from fn_adapter.upstream_bench_runner import select_stratified_lcb_items

    # Build 175 mock items: first 40 atcoder, remaining 135 covering all quotas
    items = []
    for i in range(40):
        items.append({"i": i, "task_id": f"head_{i}", "platform": "atcoder", "difficulty": "easy"})
    idx = 40
    for plat, diff, cnt in [
        ("atcoder", "easy", 10), ("atcoder", "medium", 15), ("atcoder", "hard", 47),
        ("leetcode", "easy", 15), ("leetcode", "medium", 28), ("leetcode", "hard", 20),
    ]:
        for _ in range(cnt):
            items.append({"i": idx, "task_id": f"{plat}_{diff}_{idx}", "platform": plat, "difficulty": diff})
            idx += 1
    assert len(items) == 175
    picked = select_stratified_lcb_items(items, skip_head=40, seed=42)
    assert len(picked) == 40
    assert all(it["orig_i"] >= 40 for it in picked)
    counts = Counter((it["platform"], it["difficulty"]) for it in picked)
    assert counts == {
        ("atcoder", "easy"): 4,
        ("atcoder", "medium"): 5,
        ("atcoder", "hard"): 12,
        ("leetcode", "easy"): 5,
        ("leetcode", "medium"): 8,
        ("leetcode", "hard"): 6,
    }


def test_lcb_apex_strict_pareto_cegis_and_2way_tie_skip(monkeypatch):
    import json
    import fn_adapter.upstream_bench_runner as ubr

    item = {
        "i": 0,
        "task_id": "mock_lcb_1",
        "platform": "atcoder",
        "difficulty": "hard",
        "question_content": "Print input + 1.",
        "starter_code": "",
        "public_test_cases": json.dumps([
            {"input": "1\n", "output": "2\n", "testtype": "stdin"},
            {"input": "5\n", "output": "6\n", "testtype": "stdin"},
        ]),
        "private_test_cases": json.dumps([
            {"input": "10\n", "output": "11\n", "testtype": "stdin"},
        ]),
    }

    # Case 1: A_base & B_cd reused from cache (both pass 1/2 public, fail test 1); C_div also 1/2; CEGIS fixes both!
    calls = []
    def _fake_chat(**kwargs):
        calls.append(kwargs["arm"].name)
        msg = kwargs["messages"][0]["content"]
        if "failed a public example test" in msg:
            assert "5" in msg and "6" in msg  # failing public input & expected included!
            return {"text": "```python\nprint(int(input()) + 1)\n```", "content": "", "finish": "stop", "tokens": 50, "prompt_tokens": 10, "wall_s": 0.5}
        return {"text": "```python\nprint(2)\n```", "content": "", "finish": "stop", "tokens": 40, "prompt_tokens": 10, "wall_s": 0.4}

    monkeypatch.setattr(ubr, "call_openai_chat", _fake_chat)
    reuse = {
        "T2": {"mock_lcb_1": {"code": "print(2)\n", "tokens": 100, "wall_s": 1.0, "finish": "stop"}},
        "T3_cd": {"mock_lcb_1": {"code": "print(2)\n", "tokens": 110, "wall_s": 1.1, "finish": "stop"}},
    }
    res = ubr.run_single_item_apex_coding("livecodebench", item, base_url="http://x", model="m", api_key="", reuse_caches=reuse)
    # Only C_div + CEGIS called (A_base and B_cd reused!)
    assert calls == ["C_div", "T2"]
    assert res["chosen"] == "A_base_cegis"
    assert res["passed"] is True
    assert res["selector_reason"] == "strict_pareto_cegis_promoted"
    assert res["candidate_audit"]["A_base"]["reused"] is True
    assert res["candidate_audit"]["A_base_cegis"]["hidden_passed"] is True


