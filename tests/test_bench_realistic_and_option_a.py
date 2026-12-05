from dataclasses import fields, replace
import json
from threading import Event

import pytest

from fn_adapter import bench_realistic as bench
from fn_adapter import option_a_harness as harness
from fn_adapter.option_a_harness import (
    Arm, EpisodeResult, Generation, PublicCandidate, Usage, check_usage_parity,
    run_option_a_arm, select_candidate,
)


TASK = bench.TASKS[0]
FILE, FIXED = next(iter(TASK.reference_edits.items()))
ORIGINAL = TASK.files[FILE]


def test_realistic_benchmark_integrity():
    assert bench.verify_realistic_benchmark_integrity() == {
        "integrity_passed": True, "total_tasks": 24, "families": 8, "ood_tasks": 6,
        "cross_patch_checks": 36, "pytest_runs": 132,
    }
    assert "docs/" not in bench.REALISTIC_SYSTEM_PROMPT
    for task in bench.TASKS:
        assert task.first_valid_actions and set(task.first_valid_actions) <= bench.TOOL_ARGS.keys()
        assert (task.max_turns, task.max_turn_tokens) == ((20, 4096) if task.is_ood else (16, 2048))


@pytest.mark.parametrize("task", [t for t in bench.TASKS if t.is_ood], ids=lambda t: t.task_id)
def test_natural_verbose_failures(task):
    result = bench._run_real_pytest(bench._source(task.files), {bench.PUBLIC: task.files[bench.PUBLIC]})
    assert result.assertion_failure(task.public_test_count)
    assert 4096 <= len(result.output.encode()) <= 12_288
    assert "FAILURES" in result.output and "AssertionError" in result.output


@pytest.mark.parametrize("raw", [b" short\r\n", ("a" * 12287 + "한글\n").encode()])
def test_pytest_preserves_bytes_through_display_limit(raw, monkeypatch):
    def process(argv, *, stdout, **kwargs):
        assert argv[:5] == [bench.sys.executable, "-m", "pytest", "-vv", "--tb=long"]
        stdout.write(raw)
        return type("Process", (), {"returncode": 2})()

    monkeypatch.setattr(bench.subprocess, "run", process)
    result = bench._run_real_pytest({}, {bench.PUBLIC: ""})
    assert result.output == raw[:12288].decode("utf-8", errors="ignore")


def test_public_env_raw_structured_and_edits():
    raw = bench.RealisticBenchEnv(TASK)
    structured = bench.RealisticBenchEnv(TASK, structured=True)
    assert not hasattr(structured, "task")
    assert set(raw.step("list_files", {})) == {"files"}
    first = structured.step("list_files", {})
    again = structured.step("list_files", {})
    assert again["result"] == raw.step("list_files", {})
    assert first["ok"] and first["error_type"] is None and not first["repeated"]
    assert again["repeated"] and first["state_hash"] == again["state_hash"]
    assert structured.step("read_file", {"path": bench.HIDDEN})["error_type"] == "missing_path"
    assert structured.step("read_file", {})["error_type"] == "invalid_args"
    assert structured.step("edit_file", {"path": FILE, "old_text": "x???", "new_text": ""})[
        "error_type"] == "edit_mismatch"
    assert structured.step("edit_file", {"path": bench.PUBLIC, "old_text": "a", "new_text": ""})[
        "error_type"] == "invalid_args"
    changed = structured.step("edit_file", {"path": FILE, "old_text": ORIGINAL, "new_text": FIXED})
    assert changed["ok"] and changed["state_hash"] != first["state_hash"]
    assert structured.diff() == {FILE: FIXED}

    def broken(*args, **kwargs):
        raise OSError("public runner unavailable")

    env = bench.RealisticBenchEnv(TASK, structured=True, run_pytest=broken)
    assert env.step("run_tests", {})["error_type"] == "exception"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def action(name, args=None, tokens=1):
    return name, args or {}, tokens


def edit(new=FIXED, tokens=1, old=ORIGINAL):
    return action("edit_file", {"path": FILE, "old_text": old, "new_text": new}, tokens)


class Script:
    """A transport receiving only what would be sent to Strata."""

    def __init__(self, *attempts, prefill=10, clock=None, latency=0):
        self.attempts = iter(attempts)
        self.prefill = prefill
        self.clock = clock or Clock()
        self.latency = latency
        self.resets = []
        self.requests = []

    def start_attempt(self, *, seed, timeout_s):
        self.resets.append((seed, timeout_s))
        self.steps = iter(next(self.attempts))

    def count_prefill(self, body, *, headers, timeout_s):
        return self.prefill

    def generate(self, body, *, headers, timeout_s):
        self.requests.append((body, headers, timeout_s))
        name, args, tokens = next(self.steps)
        self.clock.now += self.latency
        if name == "stop":
            return Generation({"role": "assistant", "content": "done"}, "stop", tokens, self.prefill)
        message = {"role": "assistant", "content": "", "tool_calls": [{
            "id": f"c{len(self.requests)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return Generation(message, "tool_calls", tokens, self.prefill)


def public(src, tests, *, timeout_s):
    assert set(tests) == {bench.PUBLIC} and tests[bench.PUBLIC] == TASK.files[bench.PUBLIC]
    assert timeout_s > 0
    n = TASK.public_test_count
    ok = src[FILE] == FIXED
    return bench.PytestResult(0 if ok else 1, n if ok else 1, 0 if ok else n - 1, n, "pytest log")


@pytest.mark.parametrize("arm", Arm)
def test_four_arms_pass_first_and_grade_real_hidden_once(arm):
    task = replace(TASK, hidden_test="# grader-only-173d9\n" + TASK.hidden_test)
    backend = Script([action("list_files"), edit(), action("run_tests"), action("finish")])
    commits = []

    def grade(task, diff):
        commits.append(bench.content_hash(diff))
        return bench.grade_hidden(task, diff)

    result = run_option_a_arm(task, arm, backend, seed=31, hidden_grader=grade,
                              agent_options={"reasoning_effort": "low"})
    assert result.policy_pass_at_1 and result.hidden_runs == result.attempts == 1
    assert result.model_calls == result.usage.tool_calls == 4  # reused exact public verification
    assert commits == [result.diff_sha256] == [bench.content_hash({FILE: FIXED})]
    assert len(backend.resets) == 1
    body, headers, _ = backend.requests[1]
    assert ("X-FN-Profile" in headers) == (arm != Arm.BASE)
    assert body.get("reasoning_effort") == (None if arm == Arm.BASE else "low")
    result_fields = json.loads(body["messages"][-1]["content"])
    assert ("state_hash" in result_fields) == (arm in (Arm.A_HARNESS_FEEDBACK, Arm.A_HARNESS_SELECTIVE_RETRY))
    for body, _, _ in backend.requests:
        assert "grader-only-173d9" not in json.dumps(body)
        assert all(msg["role"] != "system" for msg in body["messages"][1:])


def test_feedback_can_repair_after_public_failure_in_same_attempt():
    backend = Script([action("run_tests"), edit(), action("finish")])
    result = run_option_a_arm(TASK, Arm.A_HARNESS_FEEDBACK, backend, run_pytest=public,
                              hidden_grader=lambda *_: True)
    feedback = json.loads(backend.requests[1][0]["messages"][-1]["content"])
    assert not feedback["ok"] and feedback["error_type"] == "nonzero_exit"
    assert result.attempts == 1 and result.policy_pass_at_1


def test_selective_retry_restores_checkout_and_uses_only_remaining_budget():
    clock = Clock()
    task = replace(TASK, total_gen_token_budget=20, max_turn_tokens=20, total_prefill_token_budget=50,
                   total_tool_call_budget=7, wall_clock_budget_s=100)
    backend = Script([edit(ORIGINAL + "# first candidate\n", 7), action("finish", tokens=5)],
                     [action("read_file", {"path": FILE}), edit(tokens=3), action("finish", tokens=4)],
                     clock=clock, latency=8)
    grades = []
    timeouts = []

    def verify(src, tests, *, timeout_s):
        timeouts.append(timeout_s)
        clock.now += 5
        return public(src, tests, timeout_s=timeout_s)

    def grade(task, diff):
        grades.append(diff.copy())
        clock.now += 1000  # offline grading time is outside T
        return True

    result = run_option_a_arm(task, Arm.A_HARNESS_SELECTIVE_RETRY, backend, seed=17,
                              run_pytest=verify, hidden_grader=grade, clock=clock)
    assert backend.resets == [(17, 60), (17, 79)]
    assert [b["max_tokens"] for b, _, _ in backend.requests] == [12, 5, 8, 7, 4]
    assert timeouts == [44, 55]
    assert result.usage == Usage(20, 50, 7, 50)
    retry_messages = backend.requests[2][0]["messages"]
    assert not any(m["role"] == "tool" for m in retry_messages)
    summary = json.loads(retry_messages[-1]["content"])["retry"]["public_summary"]
    assert "1/3 passed" in summary
    read = json.loads(backend.requests[3][0]["messages"][-1]["content"])["result"]
    assert read == {"path": FILE, "content": ORIGINAL}
    assert grades == [{FILE: FIXED}]
    assert result.selected_attempt == 2 and result.model_calls == 5
    assert result.hidden_runs == 1 and result.policy_pass_at_1


@pytest.mark.parametrize("first", [[action("stop")], [action("finish")]])
def test_retry_on_no_submission_or_empty_diff(first):
    backend = Script(first, [action("finish")])
    result = run_option_a_arm(TASK, Arm.A_HARNESS_SELECTIVE_RETRY, backend,
                              hidden_grader=lambda *_: pytest.fail("no accepted source diff"))
    assert result.attempts == 2 and result.model_calls == 2
    assert result.selected_attempt is result.diff_sha256 is None
    assert result.hidden_runs == 0 and not result.policy_pass_at_1


def test_public_selection_type_and_tie_break_before_hidden():
    assert [f.name for f in fields(PublicCandidate)] == ["valid_submission", "public_passed_count"]
    with pytest.raises(TypeError):
        PublicCandidate(True, 2, hidden_passed=True)
    with pytest.raises(TypeError):
        select_candidate({"valid_submission": True, "hidden_seconds": 1.0})
    assert select_candidate(PublicCandidate(False, 99), PublicCandidate(True, 0)) == 2
    assert select_candidate(PublicCandidate(True, 3), PublicCandidate(True, 2)) == 1
    assert select_candidate(PublicCandidate(True, 2), PublicCandidate(True, 3)) == 2
    assert select_candidate(PublicCandidate(False, 0), PublicCandidate(False, 0)) is None
    first, second = ORIGINAL + "# attempt one\n", ORIGINAL + "# attempt two\n"
    backend = Script([edit(first), action("finish")], [edit(second), action("finish")])
    events = []
    def grade(task, diff):
        assert diff == {FILE: first}
        events.append(("hidden", bench.content_hash(diff)))
        return True

    result = run_option_a_arm(TASK, Arm.A_HARNESS_SELECTIVE_RETRY, backend, run_pytest=public,
                              hidden_grader=grade, record_commit=lambda digest: events.append(("commit", digest)))
    assert events == [("commit", result.diff_sha256), ("hidden", result.diff_sha256)]
    assert result.selected_attempt == 1 and result.hidden_runs == 1 and not result.policy_pass_at_1


@pytest.mark.parametrize("dimension, changes, expected_calls", [
    ("D", {"total_gen_token_budget": 1}, 1),
    ("P", {"total_prefill_token_budget": 9}, 0),
    ("K", {"total_tool_call_budget": 1}, 1),
    ("T", {"wall_clock_budget_s": 1}, 1),
    ("max_turns", {"max_turns": 1}, 1),
])
def test_hard_admission_limits(dimension, changes, expected_calls):
    clock = Clock()
    backend = Script([action("read_file", {"path": FILE})], clock=clock,
                     latency=1 if dimension == "T" else 0)
    result = run_option_a_arm(replace(TASK, **changes), Arm.BASE, backend, clock=clock)
    assert result.hidden_runs == 0 and result.model_calls == len(backend.requests) == expected_calls
    assert result.public_summaries == (f"budget exhausted: {dimension}",)
    assert result.usage.tool_calls == (1 if dimension in ("D", "K", "max_turns") else 0)


def test_final_public_verification_and_selection_obey_limits(monkeypatch):
    backend = Script([edit(), action("finish")])
    result = run_option_a_arm(replace(TASK, total_tool_call_budget=2), Arm.BASE, backend,
                              run_pytest=lambda *_a, **_k: pytest.fail("K exhausted"))
    assert result.hidden_runs == 0 and result.usage.tool_calls == 2
    clock = Clock()
    backend = Script([edit(), action("finish")], clock=clock)
    original = harness.select_candidate

    def slow_selection(*evidence):
        clock.now += 10
        return original(*evidence)

    monkeypatch.setattr(harness, "select_candidate", slow_selection)
    result = run_option_a_arm(replace(TASK, wall_clock_budget_s=10), Arm.BASE, backend, clock=clock,
                              run_pytest=public)
    assert result.hidden_runs == 0 and result.diff_sha256 is None


def test_first_attempt_wall_cutoff_and_backend_overrun():
    clock = Clock()
    backend = Script([edit()], [action("stop")], clock=clock, latency=6)
    result = run_option_a_arm(replace(TASK, wall_clock_budget_s=10), Arm.A_HARNESS_SELECTIVE_RETRY,
                              backend, clock=clock)
    assert backend.resets == [(0, 6), (0, 4)]
    assert result.hidden_runs == 0 and result.model_calls == 2 and result.usage.tool_calls == 0
    backend = Script([edit(tokens=13)])
    result = run_option_a_arm(replace(TASK, total_gen_token_budget=20), Arm.A_HARNESS_SELECTIVE_RETRY,
                              backend)
    assert result.attempts == 1 and not result.accounting_valid
    assert result.usage.generated_tokens == 13 and result.usage.tool_calls == result.hidden_runs == 0


def test_stalled_transport_stops_local_wait_without_overlapping_retry():
    release = Event()
    finished = Event()

    class Stalled(Script):
        def generate(self, body, *, headers, timeout_s):
            try:
                release.wait(5)
                return super().generate(body, headers=headers, timeout_s=timeout_s)
            finally:
                finished.set()

    backend = Stalled([edit()])
    try:
        result = run_option_a_arm(replace(TASK, wall_clock_budget_s=0.5),
                                  Arm.A_HARNESS_SELECTIVE_RETRY, backend)
        assert not finished.is_set() and result.usage.wall_clock_s < 2
        assert result.attempts == result.model_calls == 1 and result.hidden_runs == 0
        assert not result.accounting_valid and "deadline" in result.public_summaries[0]
    finally:
        release.set()
        assert finished.wait(2)


@pytest.mark.parametrize("fault", ["timeout", "prefill"])
def test_missing_or_mismatched_backend_usage_disqualifies_episode(fault):
    class Unmetered(Script):
        def generate(self, *args, **kwargs):
            if fault == "timeout":
                raise TimeoutError("stream ended without usage")
            return replace(super().generate(*args, **kwargs), prompt_tokens=11)

    backend = Unmetered([edit()])
    result = run_option_a_arm(TASK, Arm.A_HARNESS_SELECTIVE_RETRY, backend)
    assert not result.accounting_valid and not result.policy_pass_at_1
    assert result.attempts == result.model_calls == 1 and len(backend.resets) == 1
    assert result.hidden_runs == result.usage.tool_calls == 0


def row(arm, family, task, value, seed=0):
    return EpisodeResult(arm, task, family, seed, Usage(value, value, 1, value),
                         1, 1, None, None, 0, False, (), True)


@pytest.mark.parametrize("value, expected", [(95, True), (105, True), (94.999, False), (105.001, False)])
def test_parity_inclusive_bounds(value, expected):
    rows = [row(a, "f", "t", 100 if a == Arm.BASE else value) for a in Arm]
    assert check_usage_parity(rows).matched is expected


def test_parity_family_weights_seeds_and_incomplete_panels():
    rows = []
    for arm in Arm:
        for seed in range(3):
            rows.append(row(arm, "a", "one", 120 if arm != Arm.BASE else 100, seed))
        rows.extend([row(arm, "a", "two", 80 if arm != Arm.BASE else 100),
                     row(arm, "b", "three", 100)])
    assert check_usage_parity(rows).ratios[Arm.A_PURE]["generated_tokens"] == 1.0
    changed = [replace(r, usage=Usage(120, 100, 1, 100))
               if r.arm == Arm.A_PURE and r.family == "b" else r for r in rows]
    assert not check_usage_parity(changed).matched
    assert check_usage_parity(changed, family_weights={"a": 3, "b": 1}).matched
    assert not check_usage_parity([replace(r, accounting_valid=False) for r in rows]).matched
    assert not check_usage_parity([row(a, "a", "t", 0) for a in Arm]).matched
    with pytest.raises(ValueError, match="panel"):
        check_usage_parity(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        check_usage_parity(rows + rows[:1])
