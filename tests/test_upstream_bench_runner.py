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
    res = ubr.run_single_item_apex_coding("livecodebench", item, base_url="http://x", model="qwen3.8-flash-next",
                                         api_key="", reuse_caches=reuse)
    # Only C_div + CEGIS called (A_base and B_cd reused!)
    assert calls == ["C_div", "T2"]
    assert res["chosen"] == "A_base_cegis"
    assert res["passed"] is True
    assert res["selector_reason"] == "strict_pareto_cegis_promoted"
    assert res["candidate_audit"]["A_base"]["reused"] is True
    assert res["candidate_audit"]["A_base_cegis"]["hidden_passed"] is True




# --------------------------------------------------------------------------------------------------
# Strict reuse-cache signatures (cache_signature over suite/model/seed/max_tokens/lcb_sample/item ids/runner)
# --------------------------------------------------------------------------------------------------

_SIG_ITEMS = [{"i": 0, "task_id": "abc1"}, {"i": 1, "task_id": "abc2"}]


def _meta(**over):
    from fn_adapter.upstream_bench_runner import build_cache_meta, compute_item_ids_sha256

    base = dict(suite="livecodebench", model="qwen3.8-flash-next-iq3_s", seed=42, max_tokens=24576,
                lcb_sample="stratified40", item_ids_sha256=compute_item_ids_sha256(_SIG_ITEMS), runner_sha256="r1")
    base.update(over)
    return build_cache_meta(**base)


def _write_cache(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_cache_signature_is_deterministic_and_field_sensitive():
    import pytest
    from fn_adapter.upstream_bench_runner import CACHE_SIGNATURE_FIELDS, compute_cache_signature

    m = _meta()
    sig = compute_cache_signature(m)
    assert sig == compute_cache_signature(dict(reversed(list(m.items()))))  # key order irrelevant
    assert len(sig) == 64 and int(sig, 16) >= 0
    variants = {
        "suite": "humaneval_think", "model": "Qwen4-35B-A3B", "seed": 43, "max_tokens": 12288,
        "lcb_sample": "head", "item_ids_sha256": "0" * 64, "runner_sha256": "r2",
    }
    assert set(variants) == set(CACHE_SIGNATURE_FIELDS)
    for k, v in variants.items():
        assert compute_cache_signature({**m, k: v}) != sig, k
    with pytest.raises(ValueError, match="missing fields"):
        compute_cache_signature({k: v for k, v in m.items() if k != "max_tokens"})
    # Non-LiveCodeBench suites normalise lcb_sample so `--lcb-sample` cannot fragment their caches.
    assert _meta(suite="humaneval_think", lcb_sample="stratified40")["lcb_sample"] == "default"


def test_strict_reuse_accepts_only_matching_records(tmp_path: Path):
    from fn_adapter.upstream_bench_runner import _load_reuse_cache, _load_reuse_cache_checked, compute_cache_signature

    cur = _meta()
    good = {"task_id": "ok_sig", "code": "print(1)", "cache_meta": cur, "cache_signature": compute_cache_signature(cur)}
    drift_meta = _meta(runner_sha256="older_runner")
    drift = {"task_id": "runner_drift", "code": "print(1)", "cache_meta": drift_meta, "cache_signature": compute_cache_signature(drift_meta)}
    bad = {}
    for field, val in (("model", "other-model"), ("seed", 7), ("max_tokens", 8192), ("item_ids_sha256", "f" * 64), ("lcb_sample", "head")):
        mm = _meta(**{field: val})
        bad[field] = {"task_id": f"bad_{field}", "code": "print(1)", "cache_meta": mm, "cache_signature": compute_cache_signature(mm)}
    corrupt = {"task_id": "corrupt", "code": "print(1)", "cache_meta": cur, "cache_signature": "0" * 64}
    legacy = {"task_id": "legacy", "code": "print(1)"}
    _write_cache(tmp_path / "livecodebench__T2.jsonl", [good, drift, *bad.values(), corrupt, legacy])

    cache, stats = _load_reuse_cache_checked(tmp_path, "livecodebench", "T2", expected_meta=cur, strict_reuse_hash=True)
    # Phase-A audit P1-1: runner drift (prompt/preset changes) is NOT reusable under strict mode.
    assert set(cache) == {"ok_sig"}
    assert stats["accepted"] == 1 and stats["rejected"] == 8
    assert stats["reasons"]["signature_match"] == 1 and stats["reasons"]["mismatch:runner_sha256"] == 1
    assert "meta_match_runner_drift" not in stats["reasons"]
    for field in bad:
        assert stats["reasons"][f"mismatch:{field}"] == 1
    assert stats["reasons"]["signature_corrupt"] == 1 and stats["reasons"]["legacy_no_manifest"] == 1

    # Non-strict keeps the legacy reuse-everything behaviour but still reports reasons.
    loose, loose_stats = _load_reuse_cache_checked(tmp_path, "livecodebench", "T2", expected_meta=cur, strict_reuse_hash=False)
    assert len(loose) == 9 and loose_stats["rejected"] == 0 and loose_stats["reasons"]["mismatch:model"] == 1
    # Legacy call signature (no expected meta) is unchanged.
    assert len(_load_reuse_cache(tmp_path, "livecodebench", "T2")) == 9


def test_strict_reuse_legacy_records_use_manifest_metadata(tmp_path: Path):
    from fn_adapter.upstream_bench_runner import _load_reuse_cache

    cur = _meta()
    _write_cache(tmp_path / "livecodebench__T3_cd.jsonl", [{"task_id": "abc1", "code": "print(2)"}])
    manifest = {"suite": "livecodebench", "lcb_sample": "stratified40", "seed": 42, "model": cur["model"],
                "item_ids_sha256": cur["item_ids_sha256"], "runner_sha256": cur["runner_sha256"]}
    mpath = tmp_path / "manifest__livecodebench.json"
    # Phase-2 style manifest without max_tokens -> unverifiable -> refused in strict mode.
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    assert _load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur) == {}
    assert len(_load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur, strict_reuse_hash=False)) == 1
    mpath.write_text(json.dumps({**manifest, "max_tokens": 24576}), encoding="utf-8")
    assert set(_load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur)) == {"abc1"}
    mpath.write_text(json.dumps({**manifest, "max_tokens": 24576, "model": "Qwen4-35B-A3B"}), encoding="utf-8")
    assert _load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur) == {}
    # Legacy manifest written by an older runner (or without any runner hash) is refused in strict mode.
    mpath.write_text(json.dumps({**manifest, "max_tokens": 24576, "runner_sha256": "older_runner"}), encoding="utf-8")
    assert _load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur) == {}
    no_runner = {k: v for k, v in manifest.items() if k != "runner_sha256"}
    mpath.write_text(json.dumps({**no_runner, "max_tokens": 24576}), encoding="utf-8")
    assert _load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur) == {}
    assert len(_load_reuse_cache(tmp_path, "livecodebench", "T3_cd", expected_meta=cur, strict_reuse_hash=False)) == 1


def test_strict_reuse_rejects_runner_sha256_drift_regression(tmp_path: Path):
    """Phase-A audit P1-1: a `runner_sha256` change (prompt / arm preset edits) must invalidate every
    cached record under `strict_reuse_hash=True`, whether identified by signature or by bare cache_meta."""
    from fn_adapter.upstream_bench_runner import (
        STRICT_REUSE_FIELDS,
        _classify_cached_record,
        _load_reuse_cache_checked,
        compute_cache_signature,
    )

    assert "runner_sha256" in STRICT_REUSE_FIELDS
    cur = _meta(runner_sha256="runner_new")
    old_meta = _meta(runner_sha256="runner_old")
    with_sig = {"task_id": "sig", "code": "print(1)", "cache_meta": old_meta, "cache_signature": compute_cache_signature(old_meta)}
    meta_only = {"task_id": "meta_only", "code": "print(1)", "cache_meta": old_meta}
    fresh_meta_only = {"task_id": "fresh", "code": "print(1)", "cache_meta": cur}
    for rec in (with_sig, meta_only):
        ok, why = _classify_cached_record(rec, cur, compute_cache_signature(cur), None)
        assert ok is False and why == "mismatch:runner_sha256"
    ok, why = _classify_cached_record(fresh_meta_only, cur, compute_cache_signature(cur), None)
    assert ok is True and why == "meta_match"

    _write_cache(tmp_path / "livecodebench__T2.jsonl", [with_sig, meta_only, fresh_meta_only])
    cache, stats = _load_reuse_cache_checked(tmp_path, "livecodebench", "T2", expected_meta=cur, strict_reuse_hash=True)
    assert set(cache) == {"fresh"} and stats["rejected"] == 2
    loose, _ = _load_reuse_cache_checked(tmp_path, "livecodebench", "T2", expected_meta=cur, strict_reuse_hash=False)
    assert set(loose) == {"sig", "meta_only", "fresh"}


def _lcb_items():
    return [{
        "i": 0, "task_id": "lcb_sig_1", "platform": "atcoder", "difficulty": "easy",
        "question_content": "Print input + 1.", "starter_code": "",
        "public_test_cases": json.dumps([{"input": "1\n", "output": "2\n", "testtype": "stdin"}]),
        "private_test_cases": json.dumps([{"input": "41\n", "output": "42\n", "testtype": "stdin"}]),
    }]


def test_run_suite_arm_writes_signatures_and_apex_refuses_stale_model_cache(tmp_path: Path, monkeypatch):
    import fn_adapter.upstream_bench_runner as ubr

    calls: list[tuple[str, str]] = []

    def _fake_chat(**kw):
        calls.append((kw["arm"].name, kw["model"]))
        return {"text": "```python\nprint(int(input()) + 1)\n```", "content": "", "finish": "stop", "tokens": 5, "prompt_tokens": 1, "wall_s": 0.1}

    monkeypatch.setattr(ubr, "call_openai_chat", _fake_chat)
    items = _lcb_items()
    model = "qwen3.8-flash-next-iq3_s"
    out = tmp_path / "run"
    for arm in ("T2", "T3_cd", "C_div"):
        ubr.run_suite_arm("livecodebench", arm, items, base_url="http://x", model=model, api_key="", out_dir=out, lcb_sample="stratified40")
    rec = json.loads((out / "livecodebench__T2.jsonl").read_text(encoding="utf-8").splitlines()[0])
    manifest = json.loads((out / "manifest__livecodebench.json").read_text(encoding="utf-8"))
    assert rec["cache_signature"] == manifest["cache_signature"] == ubr.compute_cache_signature(rec["cache_meta"])
    assert rec["cache_meta"]["max_tokens"] == manifest["max_tokens"] == 24576
    assert rec["cache_meta"]["model"] == model and rec["backend_family"] == "qwen38_looped"

    # Same config -> APEX reuses all three candidates (no candidate LLM calls).
    calls.clear()
    res = ubr.run_suite_arm("livecodebench", "apex", items, base_url="http://x", model=model, api_key="", out_dir=out, lcb_sample="stratified40")
    assert calls == [] and res["passed"] == 1
    apex_rec = json.loads((out / "livecodebench__apex.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert all(v["reused"] for v in apex_rec["candidate_audit"].values())
    assert apex_rec["cache_signature"] == rec["cache_signature"]

    # Different model reading the same reuse dir -> stale caches refused, all candidates regenerated.
    calls.clear()
    ubr.run_suite_arm("livecodebench", "apex", items, base_url="http://x", model="qwen3.8-flash-next-iq3_s-v2", api_key="",
                      out_dir=tmp_path / "run_v2", lcb_sample="stratified40", reuse_dir=out)
    assert [c[0] for c in calls] == ["T2", "T3_cd", "C_div"]
    v2 = json.loads((tmp_path / "run_v2" / "livecodebench__apex.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert not any(v["reused"] for v in v2["candidate_audit"].values())

    # Different max_tokens -> refused too; opting out of strictness restores legacy reuse.
    calls.clear()
    ubr.run_suite_arm("livecodebench", "apex", items, base_url="http://x", model=model, api_key="",
                      out_dir=tmp_path / "run_mt", lcb_sample="stratified40", reuse_dir=out, max_tokens_override=4096)
    assert [c[0] for c in calls] == ["T2", "T3_cd", "C_div"]
    calls.clear()
    ubr.run_suite_arm("livecodebench", "apex", items, base_url="http://x", model=model, api_key="",
                      out_dir=tmp_path / "run_loose", lcb_sample="stratified40", reuse_dir=out, max_tokens_override=4096,
                      strict_reuse_hash=False)
    assert calls == []
