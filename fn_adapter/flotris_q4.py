"""Qwen4-35B-A3B (`qwen4_moe` / non-looped MoE) Specialized Execution-Search Adapter (`flotris_q4`).

Targets the four empirically diagnosed bottlenecks of non-looped 3B-active MoE models:
  1. Blind edits & wasted `run_tests` turns -> `auto_test_on_edit` runs fixed public tests
     immediately inside every successful `edit_file` response.
  2. Diagnosis paralysis (repeated read-only/probe turns on an unchanged `state_hash`) ->
     `stagnation_probe_limit` injects a concrete steering directive to apply an edit.
  3. Ghost `tools=[]` turns & unsubmitted turn exhaustion -> clean ghost recovery plus host-owned
     `AtomicCheckpoint` auto-submit on verified public pass.
  4. Correlated self-test blind spots -> `OracleFirstVerifier` synthesizes independent,
     structurally uncorrelated non-LLM checks (algebraic/contract invariants + small-N naive
     brute-force reference) strictly from `docs/spec.md` + skeleton + `tests/test_public.py`,
     emitting compact `CounterexamplePacket` hints into generation/repair under a strict
     zero-regression Pareto + anti-hardcoding gate.

Strictly isolated from `flotris_q38` (never imports it; exchanges only `CounterexamplePacket`).
"""

from __future__ import annotations

import ast
import json
import subprocess
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .anti_hardcoding import check_cegis_hardcoding_overfit
from .backend_capabilities import BackendCapabilities, infer_backend_capabilities, sanitize_chat_payload
from .bench_realistic import (
    PUBLIC,
    REALISTIC_SYSTEM_PROMPT,
    RealisticBenchEnv,
    RealisticTask,
    _run_real_pytest,
    _source,
    build_realistic_tools,
)
from .cross_verify_plugin import (
    TestOutcome,
    _post_chat_completion,
    cegis_repair_patch_via_http,
    evaluate_pareto_cegis_acceptance,
    evaluate_tests_parallel,
    extract_python_code_block,
    split_pytest_functions,
)
from .flotris_core import (
    AtomicCheckpoint,
    CounterexamplePacket,
    Ledger,
    OracleVerdict,
    stable_sha256,
)
from .option_a_harness import (
    Arm,
    BackendAccountingError,
    BudgetExceeded,
    BudgetTracker,
    _backend_call,
    _tool_calls,
    run_option_a_arm,
)
from .cross_verify_plugin import extract_partial_workspace_from_trajectory

ORACLE_FIRST_PROMPT = """You are an independent formal-verification engineer writing non-correlated executable oracles in pytest.
You see ONLY `docs/spec.md`, the initial skeleton files, and `tests/test_public.py`. You do NOT see any candidate solution.

Your goal is to expose hidden edge-case bugs that simple public examples miss. Write 6 to 10 standalone `def test_*():` functions split cleanly into TWO complementary families:

1. **Contract & Algebraic Invariant Oracles (`def test_inv_*():`)**:
   - Directly assert mathematical, structural, round-trip, monotonicity, or return-contract invariants stated in `docs/spec.md`.
   - Explicitly test ALL branches and return fields on degenerate inputs: empty inputs, single-element inputs, contradictory/unsolvable/error branches (verify EVERY field of the returned tuple/object, not just the status flag!), duplicate keys/variables, boundary transitions, and exact types.
   - Prefer postcondition assertions (e.g. `decode(encode(x)) == x`, checking residual equations, checking structural invariants, verifying every output property required by `docs/spec.md`) rather than fragile magic constants.

2. **Small-N Naive Brute-Force Reference Oracles (`def test_brute_*():`)**:
   - Inside the test function, implement a dead-simple, slow (`O(2^n)` / `O(n^3)` / `dict`-model / `Fraction`-exact) reference oracle from first principles using ONLY `docs/spec.md`.
   - Compare the implementation against your naive reference on 10–30 deterministic small random inputs (`random.Random(0)`).

Rules:
- Import ONLY from the public modules shown in `tests/test_public.py` (never private internals).
- Each `def test_*():` MUST be completely self-contained (all imports and helpers inside the function body or top-level standard library imports only).
- Each test MUST finish in < 1.5 seconds.
- Output ONLY one ```python ... ``` block containing the pytest functions. No prose."""


_BROKEN_TEST_MARKERS = (
    "SyntaxError:",
    "IndentationError:",
    "ModuleNotFoundError:",
    "ImportError:",
    "NameError:",
)


def _is_clean_oracle_failure(outcome: TestOutcome) -> bool:
    """True when an oracle failure is a genuine contract/runtime failure of the candidate, not broken test syntax."""
    if outcome.passed:
        return False
    tb = outcome.traceback_excerpt or ""
    if any(m in tb for m in _BROKEN_TEST_MARKERS) and "src/" not in tb and "src\\" not in tb:
        return False
    return True


def _classify_failure(tb: str) -> str:
    low = tb.lower()
    if "timeoutexpired" in low or "timed out" in low:
        return "TLE"
    if "assertionerror" in low or "assert " in low:
        return "WA"
    return "RE"


def _syntax_ok_map(edits: Mapping[str, str]) -> bool:
    for path, content in edits.items():
        if path.endswith(".py"):
            try:
                ast.parse(content, filename=path)
            except SyntaxError:
                return False
    return True


def synthesize_oracle_first_suite_via_http(
    task: RealisticTask,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 42,
    temperature: float = 0.0,
    caps: BackendCapabilities | None = None,
    ledger: Ledger | None = None,
) -> list[tuple[str, str]]:
    """Synthesize non-correlated invariant + small-N brute-force pytest oracles strictly from public files."""
    caps = caps or infer_backend_capabilities(model)
    spec = task.files.get("docs/spec.md", "")
    pub = task.files.get(PUBLIC, "")
    skel = "\n\n".join(
        f"### {k}\n```python\n{v}\n```"
        for k, v in sorted(task.files.items())
        if k.startswith("src/")
    )
    user_msg = (
        f"Task prompt:\n{task.prompt}\n\n"
        f"=== docs/spec.md ===\n{spec}\n\n"
        f"=== Skeleton src/ ===\n{skel}\n\n"
        f"=== tests/test_public.py ===\n```python\n{pub}\n```"
    )
    body = {
        "model": model,
        "temperature": float(temperature),
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": 4096,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": ORACLE_FIRST_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    body, _ = sanitize_chat_payload(body, caps)
    usage_sink: dict[str, int] = {}
    t0 = time.monotonic()
    raw = _post_chat_completion(
        base_url=base_url, api_key=api_key, body=body, caps=caps, usage_sink=usage_sink
    )
    dt = time.monotonic() - t0
    if ledger is not None:
        ledger.record_model_call(
            stage="q4_oracle_first_synth",
            gpu_s=dt,
            prompt_tokens=usage_sink.get("prompt_tokens", 0),
            completion_tokens=usage_sink.get("completion_tokens", 0),
        )
    code = extract_python_code_block(raw)
    return split_pytest_functions(code)


def run_oracle_suite(
    task: RealisticTask,
    edits: Mapping[str, str],
    oracle_tests: Sequence[tuple[str, str]],
    *,
    max_workers: int = 4,
    timeout_s: float = 4.0,
    runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
    ledger: Ledger | None = None,
) -> tuple[OracleVerdict, list[TestOutcome]]:
    """Run synthesized non-LLM oracle tests and package clean failures as compact `CounterexamplePacket`s."""
    if not oracle_tests:
        return OracleVerdict(True, 0, 0, 0.0, ()), []
    t0 = time.monotonic()
    fm = {**_source(task.files), **edits}
    outcomes = evaluate_tests_parallel(fm, oracle_tests, max_workers=max_workers, timeout_s=timeout_s, runner=runner)
    cpu_s = time.monotonic() - t0

    spec_h = stable_sha256(task.files.get("docs/spec.md", ""))
    cand_h = stable_sha256(dict(sorted(edits.items())))
    packets: list[CounterexamplePacket] = []
    valid_total = 0
    passed_cnt = 0
    for o in outcomes:
        if o.passed:
            valid_total += 1
            passed_cnt += 1
            continue
        if not _is_clean_oracle_failure(o):
            continue
        valid_total += 1
        is_inv = o.name.startswith("test_inv_")
        kind = "invariant" if is_inv else "brute"
        # Single-model oracle failures start as `soft` repair hints (never sole rejection of public_ok).
        hardness = "soft"
        tb_tail = (o.traceback_excerpt or "").strip()[-700:]
        packets.append(
            CounterexamplePacket(
                task_id=task.task_id,
                spec_hash=spec_h[:16],
                candidate_hash=cand_h[:16],
                shrunk_input=(o.test_source or "").strip()[:500],
                observed=_classify_failure(tb_tail),  # type: ignore[arg-type]
                oracle_kind=kind,  # type: ignore[arg-type]
                hardness=hardness,  # type: ignore[arg-type]
                repro_cmd=f"pytest -k {o.name}",
                test_name=o.name,
                actual=tb_tail,
                seed=0,
            )
        )
    if ledger is not None:
        ledger.record_oracle(
            kind="oracle_first",
            cpu_s=cpu_s,
            passed=passed_cnt,
            total=valid_total,
            packets=len(packets),
        )
    verdict = OracleVerdict(
        passed=(valid_total == passed_cnt),
        passed_count=passed_cnt,
        total_count=valid_total,
        oracle_cpu_s=round(cpu_s, 3),
        packets=tuple(packets),
    )
    return verdict, outcomes


@dataclass(frozen=True)
class Q4AdapterConfig:
    """Feature-flagged configuration for Phase 1 `flotris_q4` (every flag independently ablatable)."""

    auto_test_on_edit: bool = True
    atomic_auto_submit: bool = False  # Keep checkpointing always on; early auto-submit disabled (caused premature cutoff regressions)
    stagnation_probe_limit: int = 3   # Consecutive `run_python`-only turns with unchanged workspace before nudging
    max_ghost_recoveries: int = 8     # Bounded strictly by task.max_turns & token budget
    enable_oracle_first: bool = True
    max_inline_oracle_rounds: int = 2
    enable_post_cegis_fallback: bool = True
    enable_anti_hardcoding: bool = True
    oracle_workers: int = 4
    # Phase 2 flags (strictly off by default until Phase 1 Go gate passes)
    enable_k_plan: bool = False


@dataclass
class Q4SolveResult:
    task_id: str
    edits: dict[str, str]
    public_ok: bool
    submitted_by: str  # "model_finish" | "atomic_auto_submit" | "atomic_checkpoint_fallback" | "none"
    oracle_passed: int
    oracle_total: int
    oracle_packets: list[dict[str, Any]]
    auto_public_runs: int
    stagnation_nudges: int
    ghost_recoveries: int
    inline_oracle_triggers: int
    cegis_applied: bool
    cegis_meta: dict[str, Any]
    ledger: dict[str, Any]
    messages: list[dict[str, Any]] = field(default_factory=list)


def _format_packets_for_model(packets: Sequence[CounterexamplePacket], *, max_items: int = 3) -> list[dict[str, Any]]:
    out = []
    for p in list(packets)[:max_items]:
        out.append({
            "test_name": p.test_name,
            "oracle_kind": p.oracle_kind,
            "observed": p.observed,
            "test_code": p.shrunk_input[:450],
            "failure_tail": p.actual[-500:],
        })
    return out


def run_q4_execution_search(
    task: RealisticTask,
    backend: Any,
    *,
    seed: int = 42,
    config: Q4AdapterConfig = Q4AdapterConfig(),
    oracle_tests: Sequence[tuple[str, str]] | None = None,
    oracle_synth_fn: Callable[[RealisticTask], list[tuple[str, str]]] | None = None,
    cegis_repair_fn: Callable[[RealisticTask, Mapping[str, str], Sequence[TestOutcome]], dict[str, str] | None] | None = None,
    run_pytest=_run_real_pytest,
    oracle_runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
    evidence: Sequence[CounterexamplePacket] = (),
    ledger: Ledger | None = None,
    allow_inexact_prefill: bool = True,
) -> Q4SolveResult:
    """Execute the Phase 1 `flotris_q4` execution-driven search loop on a single task."""
    t_start = time.monotonic()
    led = ledger if ledger is not None else Ledger()

    # 1. Oracle-First: synthesize non-correlated checks strictly from docs/spec.md BEFORE editing!
    oracles: list[tuple[str, str]] = list(oracle_tests) if oracle_tests is not None else []
    if config.enable_oracle_first and oracle_tests is None and oracle_synth_fn is not None:
        try:
            oracles = list(oracle_synth_fn(task))
        except Exception:
            oracles = []

    tracker = BudgetTracker(task, allow_inexact_prefill=allow_inexact_prefill)
    tracker.begin_attempt(first_of_retry=False)
    tools = build_realistic_tools(enable_scratch_python=True)
    env = RealisticBenchEnv(task, structured=True, run_pytest=run_pytest, enable_scratch_python=True)

    sys_prompt = REALISTIC_SYSTEM_PROMPT
    if config.auto_test_on_edit:
        sys_prompt += (
            "\nNote: Every successful edit_file automatically runs the public test suite and returns "
            "`auto_public_test` in the tool response. You do not need an extra run_tests turn after editing. "
            "Read all relevant files first, apply clean edits to src/, fix any reported failures or oracle "
            "counterexamples immediately, and call finish once verified."
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": task.prompt},
    ]
    if evidence:
        pkt_payload = [json.loads(p.to_compact_json()) for p in evidence[:4]]
        messages.append({
            "role": "user",
            "content": json.dumps({
                "prior_counterexample_packets": pkt_payload,
                "instruction": "Avoid these verified failures in your implementation.",
            }, ensure_ascii=False),
        })

    best_ckpt: AtomicCheckpoint | None = None
    best_oracle_pass_set: set[str] = set()
    best_oracle_verdict = OracleVerdict(True, 0, 0, 0.0, ())
    best_oracle_outcomes: list[TestOutcome] = []

    auto_public_runs = 0
    stagnation_nudges = 0
    ghost_recoveries = 0
    inline_oracle_triggers = 0
    submitted_by = "none"
    last_state_hash = stable_sha256(dict(sorted(env.diff().items())))
    probe_only_turns = 0
    last_public_summary = "not run yet"

    def _maybe_update_checkpoint(cur_edits: dict[str, str], turn_idx: int, source: str) -> tuple[bool, OracleVerdict, list[TestOutcome]]:
        nonlocal best_ckpt, best_oracle_pass_set, best_oracle_verdict, best_oracle_outcomes
        if not cur_edits or not _syntax_ok_map(cur_edits):
            return False, best_oracle_verdict, best_oracle_outcomes
        verdict, outs = run_oracle_suite(
            task, cur_edits, oracles, max_workers=config.oracle_workers, runner=oracle_runner, ledger=led
        ) if oracles else (OracleVerdict(True, 0, 0, 0.0, ()), [])
        pass_set = {o.name for o in outs if o.passed}
        # Strict Pareto improvement over prior public-passing checkpoint (never regress passing oracles!)
        improved = (best_ckpt is None) or (pass_set >= best_oracle_pass_set and len(pass_set) >= len(best_oracle_pass_set))
        if improved and best_ckpt is not None and config.enable_anti_hardcoding and best_oracle_outcomes:
            prior_fails = [o for o in best_oracle_outcomes if not o.passed and _is_clean_oracle_failure(o)]
            if prior_fails and len(pass_set) > len(best_oracle_pass_set):
                before_map = {**_source(task.files), **best_ckpt.edits}
                after_map = {**_source(task.files), **cur_edits}
                ah = check_cegis_hardcoding_overfit(before_map, after_map, prior_fails, language="python")
                if ah.flagged:
                    improved = False
        if improved:
            best_ckpt = AtomicCheckpoint(
                edits=dict(cur_edits),
                state_hash=stable_sha256(dict(sorted(env.diff().items()))),
                public_passed=task.public_test_count,
                public_total=task.public_test_count,
                turn_index=turn_idx,
                source=source,
            )
            best_oracle_pass_set = pass_set
            best_oracle_verdict = verdict
            best_oracle_outcomes = outs
        return improved, verdict, outs

    try:
        tracker.max_tokens()
        _backend_call(tracker, backend.start_attempt, seed=seed)
        while True:
            cap = tracker.max_tokens()
            body = {
                "messages": deepcopy(messages),
                "tools": deepcopy(tools),
                "max_tokens": cap,
                "seed": seed,
            }
            prefill = _backend_call(tracker, backend.count_prefill, body, headers={"X-FN-Profile": "agent"})
            tracker.admit_model(prefill)
            t_gen = time.monotonic()
            try:
                reply = _backend_call(tracker, backend.generate, body, headers={"X-FN-Profile": "agent"})
            except TimeoutError as exc:
                raise BackendAccountingError("generation timed out without token usage") from exc
            gen_dt = time.monotonic() - t_gen
            tracker.record(reply, prefill, cap)
            led.record_model_call(
                stage="q4_agent_turn",
                gpu_s=gen_dt,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                extra={"turn": tracker.model_calls, "finish_reason": reply.finish_reason},
            )

            calls = _tool_calls(reply)
            if calls is None:
                if ghost_recoveries < config.max_ghost_recoveries:
                    ghost_recoveries += 1
                    partial = reply.message.get("content")
                    assistant_text = partial if isinstance(partial, str) and partial.strip() else "[no tool call]"
                    messages.append({"role": "assistant", "content": assistant_text})
                    remaining_turns = max(0, tracker.turn_limit - tracker.model_calls)
                    fb = {
                        "harness_feedback": "turn_truncated" if reply.finish_reason == "length" else "no_tool_call",
                        "remaining_turns": remaining_turns,
                        "last_public_status": last_public_summary,
                        "has_verified_checkpoint": best_ckpt is not None,
                        "message": (
                            "Previous turn hit max_turn_tokens before completing a tool call. "
                            "Keep thinking very brief and emit a compact edit_file patch (split large files if needed)."
                            if reply.finish_reason == "length"
                            else "Emit a concrete tool call NOW (`edit_file` to fix code, `run_python`, or `finish` if verified)."
                        ),
                    }
                    messages.append({"role": "user", "content": json.dumps(fb, ensure_ascii=False)})
                    continue
                break

            messages.append(reply.message)
            did_edit_this_turn = False
            did_run_python_this_turn = False
            stop_now = False

            for call_id, name, args in calls:
                tracker.charge_tool()
                result = env.step(name, args, timeout_s=tracker.time_left())
                tracker.time_left()

                if name == "edit_file" and isinstance(result, dict) and result.get("ok") is True:
                    did_edit_this_turn = True
                    probe_only_turns = 0
                    if config.auto_test_on_edit:
                        auto_public_runs += 1
                        try:
                            pub = env.verify_public(min(15.0, tracker.time_left()))
                            pub_ok = pub.all_passed(task.public_test_count)
                            pub_passed = pub.passed_count if pub.collected == task.public_test_count else 0
                            pub_exit = pub.exit_code
                            pub_out = (pub.output or "")[-900:]
                        except subprocess.TimeoutExpired:
                            pub_ok = False
                            pub_passed = 0
                            pub_exit = 124
                            pub_out = (
                                "TimeoutExpired (15s): public tests timed out after your edit. "
                                "Your code likely has an infinite loop or exponential blowup; fix it now."
                            )
                        last_public_summary = f"{pub_passed}/{task.public_test_count} passed (exit {pub_exit})"
                        auto_block: dict[str, Any] = {
                            "passed": pub_ok,
                            "passed_count": pub_passed,
                            "total": task.public_test_count,
                            "exit_code": pub_exit,
                        }
                        if not pub_ok:
                            auto_block["output_tail"] = pub_out
                        result = {**result, "auto_public_test": auto_block}

                        if pub_ok:
                            cur_edits = env.diff()
                            _, verdict, _ = _maybe_update_checkpoint(cur_edits, tracker.model_calls, "auto_test_on_edit")
                            if verdict.passed and config.atomic_auto_submit:
                                result["oracle_verification"] = {
                                    "passed": True,
                                    "passed_count": verdict.passed_count,
                                    "total": verdict.total_count,
                                    "action": "atomic_auto_submit",
                                }
                                messages.append({"role": "tool", "tool_call_id": call_id,
                                                 "content": json.dumps(result, ensure_ascii=False)})
                                submitted_by = "atomic_auto_submit"
                                stop_now = True
                                break
                            if verdict.passed and verdict.total_count > 0:
                                result["oracle_verification"] = {
                                    "passed": True,
                                    "passed_count": verdict.passed_count,
                                    "total": verdict.total_count,
                                    "note": (
                                        "Public tests and independent oracle checks passed (checkpoint saved). "
                                        "Run any final edge-case stress checks from docs/spec.md or call finish."
                                    ),
                                }
                            elif (
                                not verdict.passed
                                and verdict.packets
                                and inline_oracle_triggers < config.max_inline_oracle_rounds
                                and (tracker.turn_limit - tracker.model_calls) >= 2
                            ):
                                inline_oracle_triggers += 1
                                result["oracle_counterexamples"] = {
                                    "passed_count": verdict.passed_count,
                                    "total": verdict.total_count,
                                    "note": (
                                        "Public tests passed (verified checkpoint saved), but independent docs/spec.md "
                                        "oracle checks failed. Inspect these counterexamples against docs/spec.md; "
                                        "if your code violates docs/spec.md, fix it with edit_file now."
                                    ),
                                    "failing_packets": _format_packets_for_model(verdict.packets),
                                }

                elif name == "run_tests" and isinstance(result, dict):
                    if result.get("ok") is True:
                        last_public_summary = f"{task.public_test_count}/{task.public_test_count} passed"
                        cur_edits = env.diff()
                        _, verdict, _ = _maybe_update_checkpoint(cur_edits, tracker.model_calls, "run_tests")
                        if verdict.passed and config.atomic_auto_submit:
                            submitted_by = "atomic_auto_submit"
                            result = {**result, "oracle_verification": {"passed": True, "action": "atomic_auto_submit"}}
                            messages.append({"role": "tool", "tool_call_id": call_id,
                                             "content": json.dumps(result, ensure_ascii=False)})
                            stop_now = True
                            break
                        if (
                            not verdict.passed
                            and verdict.packets
                            and inline_oracle_triggers < config.max_inline_oracle_rounds
                            and (tracker.turn_limit - tracker.model_calls) >= 2
                        ):
                            inline_oracle_triggers += 1
                            result = {
                                **result,
                                "oracle_counterexamples": {
                                    "passed_count": verdict.passed_count,
                                    "total": verdict.total_count,
                                    "note": (
                                        "Public tests passed (verified checkpoint saved), but independent docs/spec.md "
                                        "oracle checks failed. Inspect and fix with edit_file if docs/spec.md requires it."
                                    ),
                                    "failing_packets": _format_packets_for_model(verdict.packets),
                                },
                            }
                    else:
                        last_public_summary = "public tests failed"

                elif name == "run_python":
                    did_run_python_this_turn = True

                if env.finished:
                    cur_edits = env.diff()
                    pub = env.last_public or env.verify_public(min(15.0, tracker.time_left()))
                    if pub.all_passed(task.public_test_count) and cur_edits:
                        _maybe_update_checkpoint(cur_edits, tracker.model_calls, "model_finish")
                        submitted_by = "model_finish"
                    messages.append({"role": "tool", "tool_call_id": call_id,
                                     "content": json.dumps(result, ensure_ascii=False)})
                    stop_now = True
                    break

                if (
                    isinstance(result, dict)
                    and not env.finished
                    and (tracker.turn_limit - tracker.model_calls) == 1
                ):
                    result = {
                        **result,
                        "final_turn_warning": "1 turn remaining. Apply final edit_file fix or call finish now.",
                    }
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": json.dumps(result, ensure_ascii=False)})

            if did_edit_this_turn:
                last_state_hash = stable_sha256(dict(sorted(env.diff().items())))
                probe_only_turns = 0
            elif did_run_python_this_turn and not stop_now:
                cur_hash = stable_sha256(dict(sorted(env.diff().items())))
                if cur_hash == last_state_hash:
                    probe_only_turns += 1
                else:
                    last_state_hash = cur_hash
                    probe_only_turns = 1
                if config.stagnation_probe_limit > 0 and probe_only_turns >= config.stagnation_probe_limit:
                    stagnation_nudges += 1
                    messages.append({
                        "role": "user",
                        "content": json.dumps({
                            "stagnation_directive": (
                                f"Workspace has not changed for {probe_only_turns} consecutive run_python probe turns. "
                                "Stop probing and apply your concrete fix to src/ via edit_file on the very next turn "
                                "(or call finish if your current verified code is complete)."
                            ),
                        }, ensure_ascii=False),
                    })
            if stop_now:
                break
    except (BudgetExceeded, BackendAccountingError, TimeoutError, subprocess.TimeoutExpired):
        pass

    # Fallback: host-owned atomic checkpoint (never lose a previously verified public-passing tree!)
    if best_ckpt is None:
        cur_edits = env.diff()
        if cur_edits and _syntax_ok_map(cur_edits):
            try:
                pr = run_pytest({**_source(task.files), **cur_edits}, {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
                if pr.exit_code == 0 and pr.collected == task.public_test_count and pr.passed_count == task.public_test_count:
                    _maybe_update_checkpoint(cur_edits, tracker.model_calls, "atomic_checkpoint_fallback")
            except Exception:
                pass
    if submitted_by == "none" and best_ckpt is not None:
        submitted_by = "atomic_checkpoint_fallback"

    final_edits = dict(best_ckpt.edits) if best_ckpt is not None else env.diff()
    public_ok = best_ckpt is not None

    # Optional 1-shot post-episode Pareto-gated CEGIS repair if public_ok passed but oracle packets remain!
    cegis_applied = False
    cegis_meta: dict[str, Any] = {"attempted": False, "accepted": False, "reason": "skipped"}
    if (
        public_ok
        and config.enable_post_cegis_fallback
        and cegis_repair_fn is not None
        and best_oracle_verdict.packets
        and oracles
    ):
        clean_fails = [o for o in best_oracle_outcomes if not o.passed and _is_clean_oracle_failure(o)]
        if clean_fails:
            cegis_meta["attempted"] = True
            t_rep = time.monotonic()
            repaired = cegis_repair_fn(task, final_edits, clean_fails)
            rep_dt = time.monotonic() - t_rep
            led.record_model_call(stage="q4_post_cegis", gpu_s=rep_dt)
            if repaired and repaired != final_edits and _syntax_ok_map(repaired):
                pr = run_pytest({**_source(task.files), **repaired}, {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
                rep_pub_ok = bool(pr.exit_code == 0 and pr.collected == task.public_test_count and pr.passed_count == task.public_test_count)
                if rep_pub_ok:
                    rep_verdict, rep_outs = run_oracle_suite(
                        task, repaired, oracles, max_workers=config.oracle_workers, runner=oracle_runner, ledger=led
                    )
                    rep_pass = {o.name for o in rep_outs if o.passed}
                    ah = None
                    if config.enable_anti_hardcoding:
                        before_map = {**_source(task.files), **final_edits}
                        after_map = {**_source(task.files), **repaired}
                        ah = check_cegis_hardcoding_overfit(before_map, after_map, clean_fails, language="python")
                        cegis_meta["anti_hardcoding"] = ah.to_dict()
                    acc, acc_reason = evaluate_pareto_cegis_acceptance(
                        best_oracle_pass_set, rep_pass, repaired_public_ok=True, anti_hardcoding=ah
                    )
                    cegis_meta.update({
                        "accepted": acc,
                        "reason": acc_reason,
                        "base_passed": len(best_oracle_pass_set),
                        "repaired_passed": len(rep_pass),
                    })
                    if acc:
                        cegis_applied = True
                        final_edits = dict(repaired)
                        best_oracle_verdict = rep_verdict
                        best_oracle_pass_set = rep_pass
                        best_oracle_outcomes = rep_outs
                else:
                    cegis_meta["reason"] = "rejected_public_failed"
            else:
                cegis_meta["reason"] = "no_bug_or_no_change"

    led.wall_s = time.monotonic() - t_start
    return Q4SolveResult(
        task_id=task.task_id,
        edits=final_edits,
        public_ok=public_ok,
        submitted_by=submitted_by,
        oracle_passed=best_oracle_verdict.passed_count,
        oracle_total=best_oracle_verdict.total_count,
        oracle_packets=[json.loads(p.to_compact_json()) for p in best_oracle_verdict.packets],
        auto_public_runs=auto_public_runs,
        stagnation_nudges=stagnation_nudges,
        ghost_recoveries=ghost_recoveries,
        inline_oracle_triggers=inline_oracle_triggers,
        cegis_applied=cegis_applied,
        cegis_meta=cegis_meta,
        ledger=led.to_dict(),
        messages=messages,
    )


# --------------------------------------------------------------------------------------------------
# v1.2 · Pure Zero-Regression Anchor + External Oracle-First Gate + Fresh-Context K-Plan Escalation
# --------------------------------------------------------------------------------------------------

_KPLAN_DIRECTIVES: tuple[str, ...] = (
    (
        "[STRATEGY B — ALTERNATIVE ALGORITHMIC DESIGN]\n"
        "A prior attempt failed the independent specification checks below. "
        "Start clean from the original skeleton and implement a fundamentally cleaner, "
        "exact algorithm/data structure that satisfies EVERY requirement in docs/spec.md "
        "and avoids the exact failures shown below. Keep edits concise and verify with run_tests before finish."
    ),
    (
        "[STRATEGY C — SPECIFICATION-FIRST SIMPLE & EXACT DESIGN]\n"
        "Prior attempts still violated the specification checks below. "
        "Prioritize 100% algorithmic correctness over micro-optimizations: decompose cleanly, "
        "handle every boundary/empty/contradictory/scale case explicitly from docs/spec.md, "
        "avoid infinite loops, verify with run_tests, and call finish."
    ),
)


@dataclass(frozen=True)
class Q4KPlanConfig:
    """Configuration for `flotris_q4` anchor + optional oracle-gated K-Plan escalation.

    Deletion-rule default (enforced after blind HeldOut50 50/50 paired evaluation):
      - `enable_self_oracle=False`, `max_escalation_plans=0`, `enable_post_cegis=False`
      - Runs the empirically verified 1.00x zero-overhead `A_anchor + Auto-Salvage` path
        (+18.2 pp across Hard16+HeldOut50 n=66, 0 reversals, exact McNemar p=0.00049).
      - Same-model self-generated `Oracle-First K-Plan` produced `b=0, c=0` at 3.33x cost
        (82.4% false-alarm escalations) and is quarantined behind `experimental_v13()`.
      - External / cross-model uncorrelated oracles can opt in via `external_oracle_kplan()`.
    """

    enable_self_oracle: bool = False
    oracle_exit_threshold: float = 0.95
    max_escalation_plans: int = 0
    plan_temperatures: tuple[float, ...] = (0.35, 0.60)
    plan_seeds: tuple[int, ...] = (101, 202)
    min_pareto_gain: int = 2
    allow_full_oracle_sweep_promotion: bool = True
    enable_anti_hardcoding: bool = True
    enable_post_cegis: bool = False
    oracle_workers: int = 4

    @classmethod
    def experimental_v13(cls) -> "Q4KPlanConfig":
        """Reproduce the quarantined v1.3 same-model self-oracle K-Plan experiment."""
        return cls(
            enable_self_oracle=True,
            oracle_exit_threshold=0.95,
            max_escalation_plans=2,
            min_pareto_gain=2,
            allow_full_oracle_sweep_promotion=True,
            enable_anti_hardcoding=True,
            enable_post_cegis=True,
        )

    @classmethod
    def external_oracle_kplan(
        cls,
        *,
        max_escalation_plans: int = 2,
        min_pareto_gain: int = 1,
        enable_post_cegis: bool = True,
    ) -> "Q4KPlanConfig":
        """Opt-in profile for heterogeneous / external uncorrelated spec oracles (v0.4.0 track)."""
        return cls(
            enable_self_oracle=True,
            oracle_exit_threshold=1.0,
            max_escalation_plans=max_escalation_plans,
            min_pareto_gain=min_pareto_gain,
            allow_full_oracle_sweep_promotion=True,
            enable_anti_hardcoding=True,
            enable_post_cegis=enable_post_cegis,
        )


def run_q4_auto_salvage(
    task: RealisticTask,
    backend: Any,
    *,
    seed: int = 42,
    run_pytest=_run_real_pytest,
    allow_inexact_prefill: bool = True,
    ledger: Ledger | None = None,
) -> dict[str, Any]:
    """Recommended 1.00x zero-overhead `flotris_q4` entry point (`A_anchor + Auto-Salvage`).

    Runs the unmodified agent harness and recovers syntactically valid, public-test-passing
    workspaces when the agent reaches turn/token limits without calling `finish()`.
    Adds zero extra LLM calls and zero regressions (pooled Hard16+HeldOut50 n=66: +18.2 pp,
    b=12, c=0, exact two-sided McNemar p=0.00049).
    """
    t0 = time.monotonic()
    led = ledger if ledger is not None else Ledger()
    edits, pub_ok, salvaged, meta = _run_pure_anchor_episode(
        task,
        backend,
        seed=seed,
        run_pytest=run_pytest,
        allow_inexact_prefill=allow_inexact_prefill,
        ledger=led,
        stage_label="A_anchor",
    )
    led.wall_s = time.monotonic() - t0
    return {
        "task_id": task.task_id,
        "chosen": "A_anchor",
        "edits": edits,
        "public_ok": pub_ok,
        "salvaged": salvaged,
        "anchor_edits": dict(edits),
        "anchor_public_ok": pub_ok,
        "escalated": False,
        "reason": "auto_salvage_recovered" if salvaged else ("anchor_strict_pass" if pub_ok else "anchor_public_fail"),
        "attempts": [meta],
        "ledger": led.to_dict(),
    }


def _run_pure_anchor_episode(
    task: RealisticTask,
    backend: Any,
    *,
    seed: int,
    run_pytest=_run_real_pytest,
    allow_inexact_prefill: bool = True,
    ledger: Ledger | None = None,
    stage_label: str = "q4_anchor",
) -> tuple[dict[str, str], bool, bool, dict[str, Any]]:
    """Run unmodified `option_a_harness` + Auto-Salvage (strict zero-regression anchor)."""
    captured: dict[str, Any] = {"edits": {}}
    traj: dict[str, Any] = {}
    t0 = time.monotonic()
    res = run_option_a_arm(
        task,
        Arm.A_HARNESS_FEEDBACK,
        backend,
        seed=seed,
        agent_options={},
        run_pytest=run_pytest,
        hidden_grader=lambda _t, ed: (captured.__setitem__("edits", dict(ed)) or True),
        enable_scratch_python=True,
        trajectory_out=traj,
        allow_inexact_prefill=allow_inexact_prefill,
    )
    dt = time.monotonic() - t0
    if ledger is not None:
        ledger.record_model_call(
            stage=stage_label,
            gpu_s=dt,
            prompt_tokens=res.usage.prefill_tokens,
            completion_tokens=res.usage.generated_tokens,
            extra={"model_calls": res.model_calls},
        )
    msgs = traj.get("messages") or []
    ckpt = extract_partial_workspace_from_trajectory(task, stage_label, msgs)
    raw_edits = dict(captured["edits"])
    strict_pub = bool(res.selected_attempt is not None and res.policy_pass_at_1 and raw_edits)
    salvaged = False
    final_edits = raw_edits
    pub_ok = strict_pub
    if not pub_ok and ckpt.syntax_ok and ckpt.edits:
        try:
            pr = run_pytest({**_source(task.files), **ckpt.edits}, {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
            if pr.exit_code == 0 and pr.collected == task.public_test_count and pr.passed_count == task.public_test_count:
                final_edits = dict(ckpt.edits)
                pub_ok = True
                salvaged = True
        except Exception:
            pass
    meta = {
        "stage": stage_label,
        "public_ok": pub_ok,
        "strict_public_ok": strict_pub,
        "salvaged": salvaged,
        "model_calls": res.model_calls,
        "gen_tokens": res.usage.generated_tokens,
        "wall_s": round(dt, 2),
    }
    return final_edits, pub_ok, salvaged, meta


def _build_conditioned_task(task: RealisticTask, directive: str, packets: Sequence[CounterexamplePacket]) -> RealisticTask:
    from dataclasses import replace

    if packets:
        pkt_lines = []
        for idx, p in enumerate(list(packets)[:4], 1):
            pkt_lines.append(
                f"### Counterexample {idx} ({p.test_name}, {p.oracle_kind}, {p.observed})\n"
                f"Test:\n```python\n{p.shrunk_input[:420]}\n```\n"
                f"Failure:\n```\n{p.actual[-420:]}\n```"
            )
        extra = f"\n\n{directive}\n\n" + "\n\n".join(pkt_lines)
    else:
        extra = (
            f"\n\n{directive}\n\n"
            "Note: A prior attempt failed to pass tests/test_public.py within budget. "
            "Write a clean, bug-free, loop-safe implementation from scratch and verify with run_tests."
        )
    return replace(task, prompt=task.prompt + extra)


def run_q4_oracle_gated_kplan(
    task: RealisticTask,
    make_backend: Callable[[float], Any],
    *,
    anchor_seed: int = 42,
    config: Q4KPlanConfig = Q4KPlanConfig(),
    oracle_tests: Sequence[tuple[str, str]] | None = None,
    oracle_synth_fn: Callable[[RealisticTask], list[tuple[str, str]]] | None = None,
    cegis_repair_fn: Callable[[RealisticTask, Mapping[str, str], Sequence[TestOutcome]], dict[str, str] | None] | None = None,
    run_pytest=_run_real_pytest,
    oracle_runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
    ledger: Ledger | None = None,
    allow_inexact_prefill: bool = True,
) -> dict[str, Any]:
    """v1.2 `flotris_q4`: Pure Zero-Regression Anchor + External Oracle-First Gate + Fresh-Context K-Plan.

    Guarantees:
      1. Attempt 1 (`A_base`) runs 100% unmodified (`option_a_harness` + Auto-Salvage) -> zero prompt
         distraction on passing tasks.
      2. External `Oracle-First` suite (`test_inv_*` + `test_brute_*`, zero hidden leakage) gates
         escalation: if `A_base` is `public_ok` and passes >= `oracle_exit_threshold` (default 90%)
         of valid oracles, return immediately in 1x time!
      3. Otherwise spawn up to `K` fresh-context strategy-bifurcated plans conditioned on the shrunk
         `CounterexamplePacket`s. Promote a new plan ONLY on Strict Pareto Superset dominance over
         the anchor's passing oracle set (plus `public_ok` and anti-hardcoding gate) -> zero regression!
    """
    t0 = time.monotonic()
    led = ledger if ledger is not None else Ledger()
    attempts: list[dict[str, Any]] = []

    # 1. Pure Zero-Regression Anchor (`A_base`, temp=0.0, untouched prompt!)
    a_edits, a_pub, a_salv, a_meta = _run_pure_anchor_episode(
        task,
        make_backend(0.0),
        seed=anchor_seed,
        run_pytest=run_pytest,
        allow_inexact_prefill=allow_inexact_prefill,
        ledger=led,
        stage_label="A_anchor",
    )

    # 2. Optional oracle synthesis/evaluation (skipped in default 1.00x Auto-Salvage mode)
    oracles: list[tuple[str, str]] = list(oracle_tests) if oracle_tests is not None else []
    if oracle_tests is None and config.enable_self_oracle and oracle_synth_fn is not None:
        try:
            oracles = list(oracle_synth_fn(task))
        except Exception:
            oracles = []

    def _score(edits: Mapping[str, str], pub_ok: bool) -> tuple[OracleVerdict, list[TestOutcome], set[str]]:
        if not pub_ok or not edits or not oracles:
            return OracleVerdict(pub_ok and not oracles, 0, len(oracles), 0.0, ()), [], set()
        v, outs = run_oracle_suite(task, edits, oracles, max_workers=config.oracle_workers, runner=oracle_runner, ledger=led)
        return v, outs, {o.name for o in outs if o.passed}

    best_name = "A_anchor"
    best_edits = dict(a_edits)
    best_pub = a_pub
    best_verdict, best_outs, best_pass = _score(best_edits, best_pub)
    a_rate = (best_verdict.passed_count / best_verdict.total_count) if best_verdict.total_count > 0 else (1.0 if a_pub else 0.0)
    a_meta.update({"oracle_passed": best_verdict.passed_count, "oracle_total": best_verdict.total_count, "oracle_rate": round(a_rate, 3)})
    attempts.append(a_meta)

    escalated = False
    if not oracles and config.max_escalation_plans == 0:
        reason = "anchor_auto_salvage_default"
    else:
        reason = "anchor_oracle_clean_exit"
    needs_escalation = (not best_pub) or (best_verdict.total_count > 0 and a_rate < config.oracle_exit_threshold)

    # 3. Oracle-Gated Fresh-Context Strategy Bifurcation (Plan B, Plan C)
    if needs_escalation and config.max_escalation_plans > 0:
        escalated = True
        reason = "anchor_retained_after_kplan"
        for k_idx in range(min(config.max_escalation_plans, len(_KPLAN_DIRECTIVES))):
            pname = f"Plan_{chr(ord('B') + k_idx)}"
            temp = config.plan_temperatures[k_idx] if k_idx < len(config.plan_temperatures) else 0.5
            pseed = config.plan_seeds[k_idx] if k_idx < len(config.plan_seeds) else (101 + 101 * k_idx)
            cond_task = _build_conditioned_task(task, _KPLAN_DIRECTIVES[k_idx], best_verdict.packets)
            p_edits, p_pub, p_salv, p_meta = _run_pure_anchor_episode(
                cond_task,
                make_backend(temp),
                seed=pseed,
                run_pytest=run_pytest,
                allow_inexact_prefill=allow_inexact_prefill,
                ledger=led,
                stage_label=pname,
            )
            p_verdict, p_outs, p_pass = _score(p_edits, p_pub)
            p_rate = (p_verdict.passed_count / p_verdict.total_count) if p_verdict.total_count > 0 else (1.0 if p_pub else 0.0)
            promoted = False
            promo_reason = "not_better"
            if p_pub and p_edits:
                if not best_pub:
                    promoted = True
                    promo_reason = "rescued_from_public_fail"
                elif p_pass >= best_pass and len(p_pass) > len(best_pass):
                    gain = len(p_pass) - len(best_pass)
                    full_sweep = (
                        config.allow_full_oracle_sweep_promotion
                        and p_verdict.total_count > 0
                        and p_verdict.passed_count == p_verdict.total_count
                    )
                    if gain < config.min_pareto_gain and not full_sweep:
                        promo_reason = f"rejected_below_min_pareto_gain_+{gain}_lt_{config.min_pareto_gain}"
                    else:
                        # Strict Pareto superset over anchor's passing oracles + anti-hardcoding check!
                        ah_ok = True
                        if config.enable_anti_hardcoding and best_outs:
                            prior_fails = [o for o in best_outs if not o.passed and _is_clean_oracle_failure(o)]
                            if prior_fails:
                                ah = check_cegis_hardcoding_overfit(
                                    {**_source(task.files), **best_edits},
                                    {**_source(task.files), **p_edits},
                                    prior_fails,
                                    language="python",
                                )
                                if ah.flagged:
                                    ah_ok = False
                                    promo_reason = "rejected_hardcoding_overfit"
                        if ah_ok:
                            promoted = True
                            promo_reason = (
                                f"strict_pareto_full_sweep_+{gain}"
                                if (full_sweep and gain < config.min_pareto_gain)
                                else f"strict_pareto_gain_+{gain}"
                            )
                elif len(p_pass) > len(best_pass):
                    promo_reason = f"rejected_regressed_{len(best_pass - p_pass)}_anchor_oracles"

            p_meta.update({
                "oracle_passed": p_verdict.passed_count,
                "oracle_total": p_verdict.total_count,
                "oracle_rate": round(p_rate, 3),
                "promoted": promoted,
                "promo_reason": promo_reason,
            })
            attempts.append(p_meta)
            if promoted:
                best_name = pname
                best_edits = dict(p_edits)
                best_pub = True
                best_verdict = p_verdict
                best_outs = p_outs
                best_pass = p_pass
                reason = f"{pname}_{promo_reason}"
                if best_verdict.total_count == 0 or p_rate >= config.oracle_exit_threshold:
                    break

    # 4. Optional 1-shot Strict-Pareto CEGIS on the final winner if small number of oracle failures remain
    cegis_meta: dict[str, Any] = {"attempted": False, "accepted": False, "reason": "skipped"}
    if best_pub and config.enable_post_cegis and cegis_repair_fn is not None and best_verdict.packets and oracles:
        clean_fails = [o for o in best_outs if not o.passed and _is_clean_oracle_failure(o)]
        if 1 <= len(clean_fails) <= 4:
            cegis_meta["attempted"] = True
            t_rep = time.monotonic()
            repaired = cegis_repair_fn(task, best_edits, clean_fails)
            led.record_model_call(stage="q4_kplan_cegis", gpu_s=time.monotonic() - t_rep)
            if repaired and repaired != best_edits and _syntax_ok_map(repaired):
                try:
                    pr = run_pytest({**_source(task.files), **repaired}, {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
                    rep_pub = bool(pr.exit_code == 0 and pr.collected == task.public_test_count and pr.passed_count == task.public_test_count)
                except Exception:
                    rep_pub = False
                if rep_pub:
                    rv, ro, rp = _score(repaired, True)
                    ah = None
                    if config.enable_anti_hardcoding:
                        ah = check_cegis_hardcoding_overfit(
                            {**_source(task.files), **best_edits},
                            {**_source(task.files), **repaired},
                            clean_fails,
                            language="python",
                        )
                        cegis_meta["anti_hardcoding"] = ah.to_dict()
                    acc, acc_reason = evaluate_pareto_cegis_acceptance(
                        best_pass, rp, repaired_public_ok=True, anti_hardcoding=ah
                    )
                    rep_gain = len(rp) - len(best_pass)
                    rep_full_sweep = (
                        config.allow_full_oracle_sweep_promotion
                        and rv.total_count > 0
                        and rv.passed_count == rv.total_count
                    )
                    if acc and rep_gain < config.min_pareto_gain and not rep_full_sweep:
                        acc = False
                        acc_reason = f"rejected_below_min_pareto_gain_+{rep_gain}_lt_{config.min_pareto_gain}"
                    cegis_meta.update({"accepted": acc, "reason": acc_reason, "base": len(best_pass), "repaired": len(rp)})
                    if acc:
                        best_name = f"{best_name}_cegis"
                        best_edits = dict(repaired)
                        best_verdict, best_outs, best_pass = rv, ro, rp
                        reason = f"{best_name}_{acc_reason}"
                else:
                    cegis_meta["reason"] = "rejected_public_failed"
            else:
                cegis_meta["reason"] = "no_bug_or_no_change"

    led.wall_s = time.monotonic() - t0
    return {
        "task_id": task.task_id,
        "chosen": best_name,
        "edits": best_edits,
        "public_ok": best_pub,
        "anchor_edits": dict(a_edits),
        "anchor_public_ok": a_pub,
        "escalated": escalated,
        "reason": reason,
        "oracle_passed": best_verdict.passed_count,
        "oracle_total": best_verdict.total_count,
        "attempts": attempts,
        "cegis": cegis_meta,
        "ledger": led.to_dict(),
    }
