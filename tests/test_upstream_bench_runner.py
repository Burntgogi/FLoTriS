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

