"""Four-arm Option A runner. Model transport and exact tokenizer are injected.

Use the same backend, decoding settings, seed, task and cache reset for a paired
experiment. The backend must enforce the request timeout and max_tokens server-side.
Completion usage includes thinking tokens. Prefill counts the whole rendered input,
including replayed history and tools, before any KV cache discount.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import defaultdict
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from threading import Thread
from typing import Callable, Mapping, Protocol, Sequence

from .bench_realistic import (
    REALISTIC_SYSTEM_PROMPT, REALISTIC_TOOLS, RealisticBenchEnv, RealisticTask,
    _run_real_pytest, build_realistic_tools, content_hash, grade_hidden,
)


class Arm(str, Enum):
    BASE = "base"
    A_PURE = "a_pure"
    A_HARNESS_FEEDBACK = "a_harness_feedback"
    A_HARNESS_SELECTIVE_RETRY = "a_harness_selective_retry"


@dataclass(frozen=True)
class Generation:
    """The assistant message, choice finish_reason and measured OpenAI-style usage."""

    message: dict
    finish_reason: str
    completion_tokens: int
    prompt_tokens: int


class Backend(Protocol):
    def start_attempt(self, *, seed: int, timeout_s: float) -> None:
        """Restore the pre-registered starting engine/cache state on every attempt."""
        ...

    def count_prefill(self, body: dict, *, headers: dict, timeout_s: float) -> int:
        """Exact dry count using the deployed template, tokenizer and profile."""
        ...

    def generate(self, body: dict, *, headers: dict, timeout_s: float) -> Generation:
        """Forward to Strata, enforce timeout/cancellation and return actual usage.

        On a timed cutoff, return a partial 'length' reply with measured usage if
        available. A transport timeout without usage makes the episode unmeterable.
        """
        ...


@dataclass(frozen=True)
class PublicCandidate:
    valid_submission: bool
    public_passed_count: int

    def __post_init__(self):
        if type(self.valid_submission) is not bool or not _count(self.public_passed_count):
            raise ValueError("invalid public selection evidence")


def select_candidate(first: PublicCandidate, second: PublicCandidate | None = None) -> int | None:
    """Return the 1-based attempt number. These two scalars are the entire interface."""
    if type(first) is not PublicCandidate or (second is not None and type(second) is not PublicCandidate):
        raise TypeError("selection requires public evidence")
    if second is not None and second.valid_submission:
        if not first.valid_submission or second.public_passed_count > first.public_passed_count:
            return 2
    return 1 if first.valid_submission else None


@dataclass(frozen=True)
class Usage:
    generated_tokens: int
    prefill_tokens: int
    tool_calls: int
    wall_clock_s: float


class BudgetExceeded(Exception):
    """An admission decision or an exhausted wall deadline."""


class BackendAccountingError(Exception):
    """An engine violated a limit or could not report exact model usage."""


def _count(value):
    return type(value) is int and value >= 0


class BudgetTracker:
    """One cumulative ledger. Attempts share all counters and the original clock."""

    def __init__(
        self,
        task: RealisticTask,
        clock: Callable[[], float] = time.monotonic,
        *,
        allow_inexact_prefill: bool = False,
    ):
        limits = (task.total_gen_token_budget, task.total_prefill_token_budget,
                  task.total_tool_call_budget, task.max_turns, task.max_turn_tokens)
        if not all(_count(n) and n > 0 for n in limits):
            raise ValueError("token, turn and tool limits must be positive integers")
        if not math.isfinite(task.wall_clock_budget_s) or task.wall_clock_budget_s <= 0:
            raise ValueError("invalid wall limit")
        self.task = task
        self.clock = clock
        self._allow_inexact_prefill = bool(allow_inexact_prefill)
        self.started = clock()
        self.deadline = self.started + task.wall_clock_budget_s
        self.generation_limit = task.total_gen_token_budget
        self.turn_limit = task.max_turns
        self.tool_limit = task.total_tool_call_budget
        self.generated = self.prefill = self.tools = self.model_calls = 0

    def begin_attempt(self, first_of_retry: bool):
        self.generation_limit = self.task.total_gen_token_budget
        self.turn_limit = self.task.max_turns
        self.tool_limit = self.task.total_tool_call_budget
        duration = self.task.wall_clock_budget_s
        if first_of_retry:
            self.generation_limit = max(1, self.generation_limit * 3 // 5)
            self.turn_limit = max(1, self.turn_limit * 3 // 5)
            self.tool_limit = max(1, self.tool_limit * 3 // 5)
            duration = duration * 3 / 5
        self.deadline = self.started + duration

    def time_left(self):
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("T")
        return remaining

    def max_tokens(self):
        self.time_left()
        if self.model_calls >= self.turn_limit:
            raise BudgetExceeded("max_turns")
        remaining = self.generation_limit - self.generated
        if remaining <= 0:
            raise BudgetExceeded("D")
        if self.prefill >= self.task.total_prefill_token_budget:
            raise BudgetExceeded("P")
        if self.tools >= self.tool_limit:
            raise BudgetExceeded("K")
        return min(self.task.max_turn_tokens, remaining)

    def admit_model(self, prefill):
        self.time_left()
        if not _count(prefill) or prefill == 0:
            raise BackendAccountingError("invalid prompt token count")
        if self.prefill + prefill > self.task.total_prefill_token_budget:
            raise BudgetExceeded("P")
        self.model_calls += 1

    def record(self, reply, prefill, cap):
        if not _count(reply.prompt_tokens) or not _count(reply.completion_tokens):
            raise BackendAccountingError("missing or invalid measured token usage")
        self.generated += reply.completion_tokens
        self.prefill += reply.prompt_tokens
        if (not self._allow_inexact_prefill and reply.prompt_tokens != prefill) or reply.completion_tokens > cap:
            raise BackendAccountingError("backend exceeded max_tokens or disagreed with exact prefill")
        if self._allow_inexact_prefill and self.prefill > self.task.total_prefill_token_budget:
            raise BudgetExceeded("P")
        self.time_left()

    def charge_tool(self):
        self.time_left()
        if self.tools >= self.tool_limit:
            raise BudgetExceeded("K")
        self.tools += 1

    def usage(self):
        return Usage(self.generated, self.prefill, self.tools, self.clock() - self.started)


@dataclass(frozen=True)
class _Attempt:
    evidence: PublicCandidate
    edits: tuple[tuple[str, str], ...]
    public_ok: bool
    summary: str


def _unsubmitted(reason, env=None):
    if env is not None and env.last_public is not None:
        reason += f"; last public verification: {env.last_public.passed_count} passed"
    return _Attempt(PublicCandidate(False, 0), (), False, reason)


def _submission(task, env, tracker):
    edits = tuple(sorted(env.diff().items()))
    if not edits:
        return _unsubmitted("no allowed source diff", env)
    # A successful edit always invalidates the last public result. A finish on
    # an already checked source tree reuses that very same fixed-suite result.
    public = env.last_public
    if public is None:
        tracker.charge_tool()
        public = env.verify_public(tracker.time_left())
    tracker.time_left()
    ok = public.all_passed(task.public_test_count)
    # A partial collection/runner error cannot inflate a candidate's score.
    passed = public.passed_count if public.collected == task.public_test_count else 0
    summary = f"fixed public suite: {passed}/{task.public_test_count} passed, exit {public.exit_code}"
    return _Attempt(PublicCandidate(True, passed), edits, ok, summary)


def _tool_calls(reply):
    msg = reply.message
    calls = msg.get("tool_calls") or []
    if (reply.finish_reason != "tool_calls" or msg.get("role") != "assistant"
            or not isinstance(calls, list) or not calls):
        return None
    parsed = []
    seen_ids = set()
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
            return None
        if call["id"] in seen_ids:
            return None
        seen_ids.add(call["id"])
        function = call.get("function")
        if call.get("type") != "function" or not isinstance(function, dict):
            return None
        if not isinstance(function.get("name"), str) or not isinstance(function.get("arguments"), str):
            return None
        try:
            args = json.loads(function["arguments"], object_pairs_hook=_distinct_keys)
        except ValueError:
            return None
        if not isinstance(args, dict):
            return None
        parsed.append((call["id"], function["name"], args))
    return parsed


def _distinct_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate argument key")
    return result


def _backend_call(tracker, method, *args, **kwargs):
    """Bound local waiting as well as setting the backend's cancellation deadline.

    A stalled transport has unknown remote state. Disqualify the episode and
    never start a retry against it. Only its transport can cancel remote inference.
    """
    timeout = tracker.time_left()
    deadline = time.monotonic() + timeout
    response = Future()

    def invoke():
        try:
            response.set_result(method(*args, **kwargs, timeout_s=tracker.time_left()))
        except BaseException as exc:
            response.set_exception(exc)

    Thread(target=invoke, daemon=True).start()
    try:
        return response.result(timeout=max(0, deadline - time.monotonic()))
    except TimeoutError:
        if response.done():
            return response.result()
        raise BackendAccountingError("backend failed to stop by its deadline") from None


def _attempt(task, arm, backend, tracker, seed, options, agent_options, previous, run_pytest,
             *, enable_scratch_python: bool = False, enable_spec_audit: bool = False,
             trace_out: dict | None = None):
    structured = arm in (Arm.A_HARNESS_FEEDBACK, Arm.A_HARNESS_SELECTIVE_RETRY)
    use_scratch = bool(enable_scratch_python and structured)
    tools = build_realistic_tools(enable_scratch_python=use_scratch)
    env = RealisticBenchEnv(task, structured=structured, run_pytest=run_pytest,
                            enable_scratch_python=use_scratch)
    headers = {} if arm == Arm.BASE else {"X-FN-Profile": "agent"}
    settings = {} if arm == Arm.BASE else dict(agent_options)
    settings.update(options)  # Explicit caller settings take precedence.
    messages = [{"role": "system", "content": REALISTIC_SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt}]
    if previous is not None:
        messages.append({"role": "user", "content": json.dumps({"retry": {
            "checkout": "original", "public_summary": previous.summary}})})
    had_earlier_failure = False
    audited_after_last_edit = False
    audit_nudge_count = 0
    try:
        tracker.max_tokens()
        _backend_call(tracker, backend.start_attempt, seed=seed)
        truncation_recoveries = 0
        while True:
            cap = tracker.max_tokens()
            body = {**deepcopy(settings), "messages": deepcopy(messages),
                    "tools": deepcopy(tools), "max_tokens": cap, "seed": seed}
            prefill = _backend_call(tracker, backend.count_prefill, body, headers=headers)
            tracker.admit_model(prefill)
            try:
                reply = _backend_call(tracker, backend.generate, body, headers=headers)
            except TimeoutError as exc:
                raise BackendAccountingError("generation timed out without token usage") from exc
            tracker.record(reply, prefill, cap)
            calls = _tool_calls(reply)
            if calls is None:
                can_recover = (
                    (structured and reply.finish_reason == "length")
                    or (arm == Arm.A_HARNESS_FEEDBACK and reply.finish_reason == "stop")
                )
                if can_recover and truncation_recoveries < 2:
                    had_earlier_failure = True
                    truncation_recoveries += 1
                    partial = reply.message.get("content")
                    assistant_text = partial if isinstance(partial, str) and partial.strip() else "[truncated response]"
                    messages.append({"role": "assistant", "content": assistant_text})
                    if reply.finish_reason == "length":
                        fb = {
                            "harness_feedback": "turn_truncated",
                            "message": (
                                "Previous turn hit max_turn_tokens before completing a tool call. "
                                "Keep reasoning concise and emit a smaller, targeted edit_file patch "
                                "(one function or section at a time)."
                            ),
                        }
                    else:
                        fb = {
                            "harness_feedback": "no_tool_call",
                            "message": (
                                "No tool call was emitted. Call edit_file, run_tests, read_file, "
                                "or finish to continue or submit."
                            ),
                        }
                    messages.append({"role": "user", "content": json.dumps(fb, ensure_ascii=False)})
                    continue
                return _unsubmitted(f"no complete submitted tool call ({reply.finish_reason})", env)
            messages.append(reply.message)
            for call_id, name, args in calls:
                tracker.charge_tool()
                result = env.step(name, args, timeout_s=tracker.time_left())
                tracker.time_left()
                if structured and not result.get("ok", True):
                    had_earlier_failure = True
                elif not structured and name == "run_tests" and not result.get("passed", True):
                    had_earlier_failure = True
                if structured and name == "edit_file" and result.get("ok") is True:
                    audited_after_last_edit = False
                elif structured and name == "run_python" and result.get("ok") is True:
                    audited_after_last_edit = True
                if (
                    enable_spec_audit
                    and use_scratch
                    and name == "run_tests"
                    and isinstance(result, dict)
                    and result.get("ok") is True
                    and not env.finished
                    and not audited_after_last_edit
                    and audit_nudge_count == 0
                    and (tracker.turn_limit - tracker.model_calls) >= 3
                ):
                    audit_nudge_count += 1
                    result = {
                        **result,
                        "spec_audit_hint": (
                            "Public tests passed, but hidden tests verify full docs/spec.md compliance. "
                            "Before calling finish, run one thorough edge-case stress check via run_python "
                            "testing boundary inputs, empty/zero/tie cases, invariants, and scale from docs/spec.md. "
                            "If any bug surfaces, fix it and re-run run_tests; otherwise call finish."
                        ),
                    }
                if (
                    arm in (Arm.A_HARNESS_FEEDBACK, Arm.A_HARNESS_SELECTIVE_RETRY)
                    and isinstance(result, dict)
                    and not env.finished
                    and (tracker.turn_limit - tracker.model_calls) == 1
                ):
                    result = {
                        **result,
                        "final_turn_warning": (
                            "Final turn (1 turn left before budget limit). "
                            "Call finish now to submit your edits."
                        ),
                    }
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": json.dumps(result, ensure_ascii=False)})
                if env.finished:
                    return _submission(task, env, tracker)
    except BudgetExceeded as exc:
        return _unsubmitted(f"budget exhausted: {exc}", env)
    except (TimeoutError, subprocess.TimeoutExpired):
        return _unsubmitted("public tool or setup timed out", env)
    finally:
        if trace_out is not None:
            trace_out["messages"] = messages
            trace_out["had_earlier_failure"] = had_earlier_failure


@dataclass(frozen=True)
class EpisodeResult:
    arm: Arm
    task_id: str
    family: str
    seed: int
    usage: Usage
    model_calls: int
    attempts: int
    selected_attempt: int | None
    diff_sha256: str | None
    hidden_runs: int
    policy_pass_at_1: bool
    public_summaries: tuple[str, ...]
    accounting_valid: bool


def run_option_a_arm(
    task: RealisticTask, arm: Arm | str, backend: Backend, *, seed: int = 0,
    options: Mapping | None = None, agent_options: Mapping | None = None,
    clock: Callable[[], float] = time.monotonic, run_pytest=_run_real_pytest,
    record_commit: Callable[[str], None] | None = None,
    hidden_grader: Callable[[RealisticTask, Mapping[str, str]], bool] = grade_hidden,
    enable_scratch_python: bool = False,
    enable_spec_audit: bool = False,
    trajectory_out: dict | None = None,
    allow_inexact_prefill: bool = False,
) -> EpisodeResult:
    """Execute one policy pass@1 episode. Only the independent grader sees hidden.

    agent_options carries pre-registered, supported thinking settings. With no
    local override the A arms use the serving agent profile's configured policy.
    Model callbacks receive only a public request body and its transport headers.
    record_commit can persist the selected SHA-256 to the experiment journal
    before the grader opens its checkout. An unsuccessful journal write aborts grading.
    """
    tracker = BudgetTracker(task, clock, allow_inexact_prefill=allow_inexact_prefill)
    arm = Arm(arm)
    options = dict(options or {})
    agent_options = dict(agent_options or {})
    if agent_options.keys() - {"reasoning_effort", "chat_template_kwargs", "thinking_budget", "reasoning_budget_tokens"}:
        raise ValueError("agent_options must contain only the registered thinking settings")
    reserved = {"messages", "tools", "max_tokens", "max_completion_tokens", "seed", "n",
                "tool_choice", "stream"}
    if reserved.intersection(options):
        raise ValueError("decoding options cannot override the benchmark protocol")
    retry = arm == Arm.A_HARNESS_SELECTIVE_RETRY
    attempts = []
    selected = digest = None
    valid_accounting = True
    attempt_traces: list[dict] = []
    try:
        tracker.begin_attempt(retry)
        tr0: dict = {}
        attempt_traces.append(tr0)
        attempts.append(_attempt(task, arm, backend, tracker, seed, options, agent_options,
                                 None, run_pytest, enable_scratch_python=enable_scratch_python,
                                 enable_spec_audit=enable_spec_audit,
                                 trace_out=tr0 if trajectory_out is not None else None))
        tracker.begin_attempt(False)  # Reopen only the remainder of the original D/P/K/T.
        if retry and not attempts[0].public_ok:
            tracker.max_tokens()
            tr1: dict = {}
            attempt_traces.append(tr1)
            attempts.append(_attempt(task, arm, backend, tracker, seed, options, agent_options,
                                     attempts[0], run_pytest, enable_scratch_python=enable_scratch_python,
                                     enable_spec_audit=enable_spec_audit,
                                     trace_out=tr1 if trajectory_out is not None else None))
    except BudgetExceeded:
        pass  # No second attempt can be admitted; the first can still be selected.
    except BackendAccountingError as exc:
        attempts.append(_unsubmitted(str(exc)))
        valid_accounting = False

    frozen = {}
    if valid_accounting:
        try:
            tracker.time_left()
            selected = select_candidate(*(a.evidence for a in attempts))
            if selected is not None:
                frozen = dict(attempts[selected - 1].edits)
                digest = content_hash(frozen)
                tracker.time_left()
                if record_commit is not None:
                    record_commit(digest)
            tracker.time_left()
        except BudgetExceeded:
            selected = digest = None
    usage = tracker.usage()  # Stop before independent grading, including the selection and hash.
    if usage.wall_clock_s >= task.wall_clock_budget_s:
        selected = digest = None
    hidden_runs = 0
    passed = False
    if selected is not None:
        hidden_runs = 1
        hidden_ok = hidden_grader(task, frozen)
        passed = bool(hidden_ok and attempts[selected - 1].public_ok)
    if trajectory_out is not None and attempt_traces:
        chosen_idx = (selected - 1) if selected is not None else len(attempt_traces) - 1
        chosen_tr = attempt_traces[chosen_idx]
        trajectory_out.update({
            "task_id": task.task_id,
            "family": task.family,
            "arm": arm.value,
            "passed": passed,
            "had_earlier_failure": bool(chosen_tr.get("had_earlier_failure", False)),
            "thinking_on": True,
            "cost": float(usage.generated_tokens),
            "messages": chosen_tr.get("messages", []),
        })
    return EpisodeResult(arm, task.task_id, task.family, seed, usage, tracker.model_calls,
                         len(attempts), selected, digest, hidden_runs, passed,
                         tuple(a.summary for a in attempts), valid_accounting)


@dataclass(frozen=True)
class ParityReport:
    matched: bool
    ratios: dict[Arm, dict[str, float | None]]


def check_usage_parity(rows: Sequence[EpisodeResult], *, family_weights: Mapping[str, float] | None = None,
                       reference: Arm = Arm.BASE) -> ParityReport:
    """Paired, unfiltered four-arm panel. Mean seeds per task, then tasks per family.

    Ratios use the pre-specified comparator (base by default). A zero reference
    mean or unmetered call makes matching inconclusive. Never drop failed episodes.
    """
    panel = {arm: {} for arm in Arm}
    metrics = ("generated_tokens", "prefill_tokens", "wall_clock_s")
    for row in rows:
        key = (row.family, row.task_id, row.seed)
        if key in panel[row.arm]:
            raise ValueError("duplicate arm/task/seed")
        if any(not math.isfinite(getattr(row.usage, m)) or getattr(row.usage, m) < 0 for m in metrics):
            raise ValueError("usage must be finite and nonnegative")
        panel[row.arm][key] = row
    shared = panel[reference].keys()
    if not shared or any(p.keys() != shared for p in panel.values()):
        raise ValueError("all four arms require the same nonempty task/seed panel")
    families = {family for family, _, _ in shared}
    weights = dict.fromkeys(families, 1.0) if family_weights is None else dict(family_weights)
    if weights.keys() != families or any(not math.isfinite(v) or v <= 0 for v in weights.values()):
        raise ValueError("pre-registered weights must cover every family with positive finite values")
    means = {}
    for arm, observations in panel.items():
        means[arm] = {}
        for metric in metrics:
            tasks = defaultdict(list)
            for (family, task, _), row in observations.items():
                tasks[family, task].append(getattr(row.usage, metric))
            by_family = defaultdict(list)
            for (family, _), values in tasks.items():
                by_family[family].append(math.fsum(values) / len(values))
            means[arm][metric] = math.fsum(
                weights[f] * math.fsum(values) / len(values) for f, values in by_family.items()
            ) / math.fsum(weights.values())
    ratios = {arm: {m: means[arm][m] / means[reference][m] if means[reference][m] else None
                    for m in metrics} for arm in Arm}
    matched = all(row.accounting_valid for row in rows) and all(
        ratio is not None and 0.95 <= ratio <= 1.05
        for values in ratios.values() for ratio in values.values())
    return ParityReport(matched, ratios)
