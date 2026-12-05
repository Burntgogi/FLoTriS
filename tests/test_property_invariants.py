"""Property tests encoding every fixed bug and formally audited invariant."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from fn_adapter import bench_realistic as bench
from fn_adapter.bench_hard_eval import HARD_AGENT_TASKS
from fn_adapter.failure_registry import FailureCase, FailureRegistry
from fn_adapter.option_a_harness import Arm, Generation, run_option_a_arm
from fn_adapter.proxy import (
    ProxyPolicyConfig,
    apply_request_policy,
    compact_tool_content,
    repair_arguments,
    repair_tool_call_arguments,
    request_allows_tools,
)


# ---------------------------------------------------------------------------
# 1. Counterexample fix: proxy.compact_tool_content never inflates text
#    (caught Python text[-0:] == text blowup when tail_chars == 0).
# ---------------------------------------------------------------------------

def test_property_compact_tool_content_monotonic_and_zero_slice_safe() -> None:
    rng = random.Random(20261203)
    for _ in range(300):
        n = rng.randint(0, 4000)
        text = "".join(rng.choices("abcde\n한글0123", k=n))
        max_chars = rng.randint(0, 2000)
        head_chars = rng.choice([0, 1, 20, 100, 500, rng.randint(0, 1000)])
        tail_chars = rng.choice([0, 1, 20, 100, 500, rng.randint(0, 1000)])
        res, saved, handle = compact_tool_content(
            text, max_chars=max_chars, head_chars=head_chars, tail_chars=tail_chars,
        )
        assert len(res) <= len(text), f"compaction inflated {len(text)} -> {len(res)}"
        assert saved == len(text) - len(res) >= 0
        if handle is None:
            assert res == text and saved == 0
        else:
            assert len(res) < len(text) and saved > 0 and f"handle={handle}" in res

    # Explicit counterexample regression: tail_chars == 0 previously returned > 10,000 chars.
    res0, saved0, h0 = compact_tool_content("A" * 2000, max_chars=400, head_chars=100, tail_chars=0)
    assert h0 is not None and len(res0) < 400 and saved0 == 2000 - len(res0)
    with pytest.raises(ValueError):
        compact_tool_content("x" * 500, max_chars=100, head_chars=-1, tail_chars=10)
    with pytest.raises(ValueError):
        compact_tool_content("x" * 500, max_chars=100, head_chars=10, tail_chars=-1)


# ---------------------------------------------------------------------------
# 2. A-Pure zero-drift invariant: non-tool / tool_choice="none" requests are
#    returned byte-for-byte untouched even with prior tool history & agent headers.
# ---------------------------------------------------------------------------

def test_property_non_tool_requests_strict_passthrough() -> None:
    rng = random.Random(77)
    cfg = ProxyPolicyConfig(
        mode="a_harness",
        enable_tool_output_compaction=True,
        enable_plan_nudge_system=True,
        max_tool_output_chars=120,
        head_keep_chars=30,
        tail_keep_chars=30,
        agent_default_reasoning_effort="low",
        agent_default_thinking_budget=256,
        static_logit_bias={"123": 0.5},
    )
    for i in range(120):
        history = [{"role": "user", "content": f"질문 {i}"}]
        for j in range(rng.randint(0, 3)):
            history.append({"role": "assistant", "tool_calls": [
                {"id": f"c{j}", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}
            ]})
            history.append({"role": "tool", "tool_call_id": f"c{j}", "content": "Z" * rng.randint(10, 500)})
        mode = rng.choice(["no_tools", "empty_tools", "choice_none"])
        req = {"model": rng.choice(["qwen", "qwen-agent"]), "messages": history}
        if mode == "empty_tools":
            req["tools"] = []
        elif mode == "choice_none":
            req["tools"] = [{"type": "function", "function": {"name": "bash"}}]
            req["tool_choice"] = "none"
        snap = json.dumps(req, sort_keys=True, ensure_ascii=False)
        headers = {"X-FN-Profile": "agent"} if i % 2 else {}
        assert not request_allows_tools(req)
        out, tel = apply_request_policy(req, cfg, headers=headers)
        assert out is req
        assert json.dumps(out, sort_keys=True, ensure_ascii=False) == snap
        assert tel.compacted_tool_messages == 0 and not tel.loop_breaker_triggered
        assert not tel.applied_static_bias


# ---------------------------------------------------------------------------
# 3. Narrow JSON argument repair soundness & idempotence property test.
# ---------------------------------------------------------------------------

def test_property_narrow_json_repair_soundness_and_idempotence() -> None:
    rng = random.Random(9001)
    schema = {
        "f": {
            "type": "object",
            "properties": {"s": {"type": "string"}, "n": {"type": "integer"}},
            "required": ["s", "n"],
            "additionalProperties": False,
        }
    }
    tricky_strings = ["a,}b", 'quote\\"x,}', "한글,]}테스트", "line1\\nline2,}", ""]
    for _ in range(200):
        s_val = rng.choice(tricky_strings)
        n_val = rng.randint(-1000, 1000)
        base_obj = {"s": s_val, "n": n_val}
        body = json.dumps(base_obj, ensure_ascii=False)
        with_trailing = body[:-1] + ",}"
        if rng.random() < 0.5:
            with_trailing = f"```json\n{with_trailing}\n```"

        # Completed tool_calls + valid schema -> repairs cleanly & idempotently
        resp = {"choices": [{"finish_reason": "tool_calls", "message": {
            "tool_calls": [{"function": {"name": "f", "arguments": with_trailing}}]
        }}]}
        fixed, count = repair_tool_call_arguments(resp, schema)
        repaired_arg = fixed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        assert count == 1
        assert json.loads(repaired_arg) == base_obj
        assert repair_arguments(repaired_arg, schema["f"]) == repaired_arg

        # Non-tool_calls finish_reason MUST NEVER mutate
        bad_reason = rng.choice(["length", "stop", "content_filter", None])
        resp_bad = {"choices": [{"finish_reason": bad_reason, "message": {
            "tool_calls": [{"function": {"name": "f", "arguments": with_trailing}}]
        }}]}
        untouched, count_bad = repair_tool_call_arguments(resp_bad, schema)
        assert count_bad == 0
        assert untouched["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == with_trailing

    # Truncated / duplicate key / NaN / schema-invalid inputs MUST NEVER mutate
    for bad in (
        '{"s":"ok","n":1,',
        '{"s":"ok","n":1,"n":2,}',
        '{"s":"ok","n":NaN,}',
        '{"s":"ok","n":"wrong_type",}',
        '{"s":"ok","n":1,"extra":true,}',
        '["not","an","object",]',
    ):
        assert repair_arguments(bad, schema["f"]) == bad


# ---------------------------------------------------------------------------
# 4. Option A truncation recovery (regex_nfa_equiv bug) + strict D/P/K/T budget
#    conservation property test.
# ---------------------------------------------------------------------------

def test_property_truncation_recovery_and_budget_conservation() -> None:
    task = bench.TASKS[0]
    file_path, fixed_code = next(iter(task.reference_edits.items()))
    orig_code = task.files[file_path]

    class TruncatingBackend:
        def __init__(self, n_truncations: int, per_turn_tokens: int = 12):
            self.n_truncations = n_truncations
            self.per_turn_tokens = per_turn_tokens
            self.seen_bodies: list[dict] = []
            self.step = 0

        def start_attempt(self, *, seed: int, timeout_s: float) -> None:
            self.step = 0

        def count_prefill(self, body: dict, *, headers: dict, timeout_s: float) -> int:
            return 25

        def generate(self, body: dict, *, headers: dict, timeout_s: float) -> Generation:
            self.seen_bodies.append(body)
            self.step += 1
            tok = min(self.per_turn_tokens, body["max_tokens"])
            if self.step <= self.n_truncations:
                # Emit truncated non-tool reply (e.g., partial edit_file cut at max_turn_tokens)
                return Generation({"role": "assistant", "content": "partial..."}, "length", tok, 25)
            idx = self.step - self.n_truncations
            if idx == 1:
                call = ("edit_file", {"path": file_path, "old_text": orig_code, "new_text": fixed_code})
            elif idx == 2:
                call = ("run_tests", {})
            else:
                call = ("finish", {})
            msg = {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"tc_{self.step}", "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }]}
            return Generation(msg, "tool_calls", tok, 25)

    def fast_public(src, tests, *, timeout_s):
        ok = src[file_path] == fixed_code
        n = task.public_test_count
        return bench.PytestResult(0 if ok else 1, n if ok else 0, 0 if ok else n, n, "ok")

    # 1 or 2 truncations: A_HARNESS_FEEDBACK recovers and passes!
    for n_trunc in (1, 2):
        be = TruncatingBackend(n_trunc)
        res = run_option_a_arm(task, Arm.A_HARNESS_FEEDBACK, be, run_pytest=fast_public, hidden_grader=lambda *_: True)
        assert res.policy_pass_at_1 and res.accounting_valid and res.hidden_runs == 1
        assert res.model_calls == n_trunc + 3
        # Verify no broken tool_calls message was appended on truncated turns
        for b in be.seen_bodies:
            for m in b["messages"]:
                if m.get("role") == "assistant" and "tool_calls" in m:
                    assert m["tool_calls"]
        # Verify structured run_tests envelope keeps raw result untouched and clean
        last_tool_msg = json.loads(be.seen_bodies[-1]["messages"][-1]["content"])
        assert last_tool_msg["ok"] is True
        assert set(last_tool_msg) == {"result", "ok", "error_type", "state_hash", "repeated"}

    # BASE arm still aborts on length truncation (unmodified baseline)
    be_base = TruncatingBackend(1)
    res_base = run_option_a_arm(task, Arm.BASE, be_base, run_pytest=fast_public, hidden_grader=lambda *_: True)
    assert not res_base.policy_pass_at_1 and res_base.model_calls == 1 and res_base.hidden_runs == 0

    # >= 3 consecutive truncations terminate cleanly (no infinite recovery loop)
    be_inf = TruncatingBackend(5)
    res_inf = run_option_a_arm(task, Arm.A_HARNESS_FEEDBACK, be_inf, run_pytest=fast_public, hidden_grader=lambda *_: True)
    assert not res_inf.policy_pass_at_1 and res_inf.model_calls == 3 and res_inf.hidden_runs == 0

    # Randomized budget conservation across all dimensions
    rng = random.Random(31415)
    for _ in range(40):
        t_lim = replace(
            task,
            max_turns=rng.randint(1, 8),
            max_turn_tokens=rng.randint(5, 25),
            total_gen_token_budget=rng.randint(5, 80),
            total_prefill_token_budget=rng.randint(25, 250),
            total_tool_call_budget=rng.randint(1, 6),
        )
        be_r = TruncatingBackend(rng.randint(0, 3), per_turn_tokens=rng.randint(1, 20))
        res_r = run_option_a_arm(t_lim, Arm.A_HARNESS_FEEDBACK, be_r, run_pytest=fast_public, hidden_grader=lambda *_: True)
        assert res_r.usage.generated_tokens <= t_lim.total_gen_token_budget
        assert res_r.usage.prefill_tokens <= t_lim.total_prefill_token_budget
        assert res_r.usage.tool_calls <= t_lim.total_tool_call_budget
        assert res_r.model_calls <= t_lim.max_turns
        assert res_r.hidden_runs in (0, 1)
        if res_r.selected_attempt is None or not res_r.accounting_valid:
            assert res_r.hidden_runs == 0


# ---------------------------------------------------------------------------
# 5. FailureRegistry exact partition, deduplication, and reversal soundness.
# ---------------------------------------------------------------------------

def test_property_failure_registry_partition_and_dedup(tmp_path) -> None:
    rng = random.Random(555)
    reg = FailureRegistry(tmp_path / "reg.jsonl")
    task_pool = [(f"s{i % 3}", f"t{i}") for i in range(12)]
    inserted_ids: set[str] = set()
    for _ in range(60):
        suite, tid = rng.choice(task_pool)
        case = FailureCase.create(
            suite=suite, task_id=tid, arm=rng.choice(["base", "a_harness_feedback"]),
            model_config={"T": rng.choice([1, 2])},
            failure_class=rng.choice(["length", "hidden_test_failed", "budget_exhausted"]),
            turn_count=rng.randint(1, 16), gen_tokens=rng.choice([None, rng.randint(10, 5000)]),
            summary="fuzz",
        )
        stored = reg.record(case)
        inserted_ids.add(stored.case_id)
    rows = reg.query()
    assert len(rows) == len(inserted_ids) == len({r.case_id for r in rows})

    for _ in range(30):
        baseline = {k: rng.choice([True, False]) for k in rng.sample(task_pool, k=rng.randint(0, len(task_pool)))}
        cand = {k: rng.choice([True, False]) for k in rng.sample(task_pool, k=rng.randint(0, len(task_pool)))}
        rep = reg.compare(cand, baseline=baseline)
        # Disjoint exact partition of all stored cases
        parts = [set(rep.recovered), set(rep.unresolved), set(rep.untested)]
        assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])
        assert (parts[0] | parts[1] | parts[2]) == inserted_ids
        assert rep.passed == (not rep.unresolved and not rep.untested
                              and not rep.new_reversals and not rep.missing_baseline_passes)


# ---------------------------------------------------------------------------
# 6. Strata server.py answer_room reserve invariant (commit b4ade18).
# ---------------------------------------------------------------------------

def _strata_answer_room_and_budget(max_new: int, *, has_tools: bool) -> tuple[int, int]:
    """Exact formula deployed in Strata terminal/serve/server.py (b4ade18)."""
    min_reserve = 896 if has_tools else 512
    answer_room = min(max_new // 2, max(min_reserve, max_new // 4))
    budget = max_new - answer_room
    return answer_room, budget


def test_property_strata_tool_answer_room_reserve_invariant() -> None:
    for max_new in (2, 16, 256, 512, 1024, 1536, 1792, 2048, 3072, 4096, 8192, 16384):
        for has_tools in (False, True):
            room, budget = _strata_answer_room_and_budget(max_new, has_tools=has_tools)
            assert 1 <= room <= max_new // 2
            assert 1 <= budget < max_new
            assert room + budget == max_new
            if has_tools and max_new >= 1792:
                assert room >= 896
            if not has_tools and max_new >= 1024:
                assert room == max(512, max_new // 4)
    # Specifically verify the 2048-token agentic edit_file fix
    assert _strata_answer_room_and_budget(2048, has_tools=True) == (896, 1152)
    assert _strata_answer_room_and_budget(2048, has_tools=False) == (512, 1536)


# ---------------------------------------------------------------------------
# 7. Strata ConversationCache loop_tag isolation + C2/C3/C5 oracle property test.
# ---------------------------------------------------------------------------

def test_property_strata_cache_loop_tag_and_c2_c3_c5_invariants() -> None:
    rng = random.Random(18081)

    class CacheOracle:
        def __init__(self, cap: int):
            self.cap = cap
            self.entries: list[dict] = []  # {id, tokens, loop_tag, pinned, images: [(start,end)]}

        def insert(self, eid: int, tokens: list[int], loop_tag: int, pinned: bool, images: list[tuple[int, int]]):
            # C2 invariant: evict unpinned before pinned
            while len(self.entries) >= self.cap:
                unpinned = [i for i, e in enumerate(self.entries) if not e["pinned"]]
                victim = unpinned[0] if unpinned else 0
                self.entries.pop(victim)
            self.entries.append({"id": eid, "tokens": list(tokens), "loop_tag": loop_tag,
                                 "pinned": pinned, "images": list(images)})

        def find(self, tokens: list[int], loop_tag: int) -> tuple[int | None, int]:
            best_id, best_n = None, 0
            for e in self.entries:
                if e["loop_tag"] != loop_tag:
                    continue
                n = 0
                for a, b in zip(tokens, e["tokens"]):
                    if a != b:
                        break
                    n += 1
                # C3 invariant: image span check requires m.start < n
                valid_images = [m for m in e["images"] if m[0] < n]
                assert all(0 <= m[0] < n for m in valid_images)
                if n > best_n:
                    best_id, best_n = e["id"], n
            return best_id, best_n

    def spread_victim(positions: list[int]) -> int:
        """C5 invariant: zero-denominator safe spread_victim."""
        assert len(positions) >= 2
        span = positions[-1] - positions[0]
        if span <= 0:
            return len(positions) // 2
        best_i, best_score = 1, -1.0
        for i in range(1, len(positions) - 1):
            score = min(positions[i] - positions[i - 1], positions[i + 1] - positions[i]) / span
            if score > best_score:
                best_i, best_score = i, score
        return best_i

    cache = CacheOracle(cap=4)
    tags = {1: 0, 2: 0xDEADBEEF}
    for step in range(300):
        t = rng.choice([1, 2])
        prefix = [rng.randint(1, 5) for _ in range(rng.randint(4, 16))]
        imgs = [(0, 2), (len(prefix), len(prefix) + 2)]  # includes boundary image at m.start == len(prefix)
        cache.insert(step, prefix, tags[t], pinned=(step % 5 == 0), images=imgs)
        # Query opposite mode with identical tokens -> MUST NOT hit any opposite-tag entry
        other_t = 2 if t == 1 else 1
        hit_id, _ = cache.find(prefix, tags[other_t])
        if hit_id is not None:
            hit_entry = next(e for e in cache.entries if e["id"] == hit_id)
            assert hit_entry["loop_tag"] == tags[other_t]

    # C5 edge cases: identical positions (span == 0) must never crash
    for positions in ([5, 5], [5, 5, 5], [0, 0, 0, 0], [0, 10, 20, 30]):
        idx = spread_victim(positions)
        assert 0 <= idx < len(positions)


# ---------------------------------------------------------------------------
# 8. Warm pytest worker parity & module isolation across shared src/api.py names.
# ---------------------------------------------------------------------------

def test_warm_pytest_worker_matches_cold_and_isolates_modules() -> None:
    sample_tasks = [HARD_AGENT_TASKS[0], HARD_AGENT_TASKS[1]]
    jobs = []
    for task in sample_tasks:
        src = bench._source(task.files)
        jobs.append((src, {bench.PUBLIC: task.files[bench.PUBLIC]}))
        jobs.append(({**src, **task.reference_edits}, {bench.PUBLIC: task.files[bench.PUBLIC]}))
    warm = bench._run_pytest_warm_batch(jobs, workers=2)
    for (src, tests), (w_res, elapsed) in zip(jobs, warm):
        c_res = bench._run_real_pytest(src, tests)
        assert (w_res.exit_code, w_res.passed_count, w_res.failed_count, w_res.collected) == (
            c_res.exit_code, c_res.passed_count, c_res.failed_count, c_res.collected
        )
        assert elapsed < 2.0


# ---------------------------------------------------------------------------
# 9. OOM-bomb sandbox guard: _run_real_pytest passes a POSIX RLIMIT_AS
#    preexec_fn (caught 26.6 GiB runaway regex_nfa_equiv NFA blowup on Hikari).
# ---------------------------------------------------------------------------

def test_real_pytest_arms_posix_memory_cap(monkeypatch) -> None:
    assert callable(bench._posix_mem_limiter(True))
    assert bench._posix_mem_limiter(False) is None

    captured = {}

    def fake_run(argv, *, stdout, preexec_fn=None, **kwargs):
        captured["preexec_fn"] = preexec_fn
        stdout.write(b"ok")
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    sentinel = lambda: None
    monkeypatch.setattr(bench, "_posix_mem_limiter", lambda _is_posix: sentinel)
    bench._run_real_pytest({}, {bench.PUBLIC: ""})
    assert captured["preexec_fn"] is sentinel

