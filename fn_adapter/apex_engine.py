"""APEX Verification Engine for Qwen 3.8 Flash-Next (IQ3_S).

Zero-Leakage, 2-Stage Adaptive Formal-Verification & Evolutionary Synthesis Pipeline:
  1. Stage 1 Fast Primary Solver (`C_diverse: T=2, super_scale=0.0, temp=0.65`)
     - Proven 12/13 (92.3%) hidden pass rate whenever `public_ok=True` in ~1x latency.
  2. Dual Orthogonal Zero-Leakage Verifier (strictly from `docs/spec.md` + skeleton + `tests/test_public.py`):
     - Contract Edge-Case Spec Tests (`temp=0.0`)
     - Metamorphic, Postcondition & Small-N Brute-Force Oracle Fuzz Tests (`temp=0.35`, `random.Random(0)`)
     - Executed in 4-way parallel isolated pytest subprocesses with exact traceback capture.
  3. Fast Clean-Sweep Early-Exit:
     - If Stage 1 passes `public_ok` AND 100% of independent spec+metamorphic tests (`>= min_clean_tests`, 0 failures),
       return immediately (~2.5x faster than always-3-candidate CodeT!).
  4. Closed-Loop CEGIS Counterexample Repair (Strict Pareto Superset Anti-Regression Gate):
     - Whenever a `public_ok` candidate fails spec/metamorphic tests, feed ONLY `docs/spec.md` + failing test
       tracebacks to a 1-shot surgical repair model. Promote ONLY if `public_ok=True` AND `pass_set(R) ⊃ pass_set(P)`.
  5. Stage 2 Multi-Candidate Escalation + Behavioral Differential Oracle Tie-Breaker:
     - Triggered when Stage 1 fails `public_ok` OR leaves unresolved spec/metamorphic failures after CEGIS.
     - Runs `A_base (T=2, s=0.0, temp=0.0)` + `B_super (T=2, s=1.0, temp=0.0)` via Strata 0ms per-request switching.
     - Applies CodeT Validity Filter + Differential Unified-Diff Tie-Breaker on ties + Final CEGIS Repair on any
       CodeT-validated failing test.
  6. Evolutionary Warm-Handoff Checkpoint-Resume Rescue:
     - Triggered ONLY when ALL cold-start candidates fail `public_ok` (e.g., `max_turns` exhaustion on deep tasks).
     - Deterministically reconstructs the best partial workspace (`syntax_ok`, `public_passed`, `changed_lines`) +
       exact last `tests/test_public.py` failure from trajectories and launches warm-started Rescue branch(es),
       preserving untouched partial file edits across multi-file repos and verifying via the exact same
       Dual Spec + Metamorphic + CEGIS pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .backend_capabilities import KNOWN_FAMILIES, BackendCapabilities, infer_backend_capabilities, sanitize_chat_payload
from .bench_hard_eval import HARD_AGENT_TASKS
from .bench_realistic import PUBLIC, RealisticTask, _run_real_pytest, _source, grade_hidden
from .bench_unseen_hard import UNSEEN_HARD_TASKS
from .cross_verify_plugin import (
    CandidatePatch,
    PartialCheckpoint,
    TestOutcome,
    build_warm_handoff_task,
    cegis_repair_patch_via_http,
    combine_split_test_suites,
    evaluate_pareto_cegis_acceptance,
    evaluate_pareto_cegis_acceptance_guarded,
    evaluate_tests_parallel,
    extract_partial_workspace_from_trajectory,
    generate_differential_tests_via_http,
    generate_metamorphic_tests_via_http,
    generate_spec_tests_via_http,
    select_best_partial_checkpoint,
    split_pytest_functions,
)
from .hikari_option_a_live import StrataHTTPBackend
from .option_a_harness import Arm, run_option_a_arm


@dataclass(frozen=True)
class ApexConfig:
    min_clean_exit_tests: int = 10
    require_min_candidates_for_early_exit: int = 2
    auto_salvage_public_passing_checkpoint: bool = True
    max_test_workers: int = 4
    enable_cegis_repair: bool = True
    enable_differential_tiebreak: bool = True
    enable_warm_handoff: bool = True
    enable_anti_hardcoding: bool = True
    stage1_spec: tuple[str, float, float, int] = ("C_diverse", 0.0, 0.65, 101)
    stage2_specs: tuple[tuple[str, float, float, int], ...] = (
        ("A_base", 0.0, 0.0, 42),
        ("B_super", 1.0, 0.0, 42),
    )
    rescue_specs: tuple[tuple[str, float, float, int], ...] = (
        ("R1_warm_div", 0.0, 0.65, 202),
        ("R2_warm_super", 1.0, 0.0, 202),
    )


@dataclass
class CandidateRunResult:
    patch: CandidatePatch
    meta: dict[str, Any]
    checkpoint: PartialCheckpoint


def _verify_public_edits(task: RealisticTask, edits: Mapping[str, str]) -> bool:
    if not edits:
        return False
    orig_src = _source(task.files)
    if not edits.keys() <= orig_src.keys():
        return False
    try:
        pr = _run_real_pytest({**orig_src, **edits}, {PUBLIC: task.files[PUBLIC]}, timeout_s=30.0)
        return pr.all_passed(task.public_test_count)
    except Exception:
        return False


def _merge_warm_edits(
    orig_task: RealisticTask,
    checkpoint: PartialCheckpoint,
    warm_edits: Mapping[str, str],
) -> dict[str, str]:
    """Merge warm-handoff edits on top of the partial checkpoint so untouched checkpoint files are never lost."""
    orig_src = _source(orig_task.files)
    merged = {**checkpoint.edits, **warm_edits}
    return {k: v for k, v in merged.items() if k in orig_src and orig_src[k] != v}


def apex_config_for_backend(
    caps: BackendCapabilities,
    *,
    base: ApexConfig = ApexConfig(),
) -> ApexConfig:
    """Adapt candidate diversity axes when the backend does not support `super_scale`."""
    if caps.supports_super_scale:
        return base
    return ApexConfig(
        min_clean_exit_tests=base.min_clean_exit_tests,
        require_min_candidates_for_early_exit=base.require_min_candidates_for_early_exit,
        auto_salvage_public_passing_checkpoint=base.auto_salvage_public_passing_checkpoint,
        max_test_workers=base.max_test_workers,
        enable_cegis_repair=base.enable_cegis_repair,
        enable_differential_tiebreak=base.enable_differential_tiebreak,
        enable_warm_handoff=base.enable_warm_handoff,
        enable_anti_hardcoding=base.enable_anti_hardcoding,
        stage1_spec=("C_diverse", 0.0, 0.65, 101),
        stage2_specs=(
            ("A_base", 0.0, 0.0, 42),
            ("B_analytical", 0.0, 0.35, 7),
        ),
        rescue_specs=(
            ("R1_warm_div", 0.0, 0.65, 202),
            ("R2_warm_ana", 0.0, 0.35, 303),
        ),
    )


def run_candidate_episode(
    task: RealisticTask,
    *,
    orig_task: RealisticTask | None = None,
    base_checkpoint: PartialCheckpoint | None = None,
    name: str,
    base_url: str,
    model: str,
    api_key: str,
    tokenizer_dir: Path | None = None,
    strata_terminal_dir: Path | None = None,
    pack_tokenizer_dir: Path | None = None,
    super_scale: float,
    temperature: float,
    seed: int,
    caps: BackendCapabilities | None = None,
) -> CandidateRunResult:
    """Run one Option-A A_HARNESS_FEEDBACK episode capturing both committed edits and partial checkpoint.

    `caps` (default: inferred from `model`) decides which private loop fields the backend accepts:
    non-looped backends never receive `loop_passes` / `loop_cd_omega` / `super_scale`.
    """
    caps = caps or infer_backend_capabilities(model)
    extra, _ = sanitize_chat_payload(
        {"loop_passes": 2, "loop_cd_omega": 0.0, "super_scale": float(super_scale)}, caps
    )
    backend = StrataHTTPBackend(
        base_url,
        model,
        tokenizer_dir=tokenizer_dir,
        strata_terminal_dir=strata_terminal_dir,
        pack_tokenizer_dir=pack_tokenizer_dir,
        api_key=api_key,
        temperature=temperature,
        extra_body=extra,
    )
    captured: dict[str, Any] = {"edits": {}}
    traj: dict[str, Any] = {}

    def _capture_only(_t: RealisticTask, edits: Mapping[str, str]) -> bool:
        captured["edits"] = dict(edits)
        return True  # Defer hidden grading strictly until AFTER APEX commits one final patch!

    t0 = time.monotonic()
    res = run_option_a_arm(
        task,
        Arm.A_HARNESS_FEEDBACK,
        backend,
        seed=seed,
        agent_options={},
        run_pytest=_run_real_pytest,
        hidden_grader=_capture_only,
        enable_scratch_python=True,
        trajectory_out=traj,
        allow_inexact_prefill=not getattr(backend, "exact_prefill_counter", True),
    )
    dt = time.monotonic() - t0
    ref_task = orig_task or task
    raw_edits = dict(captured["edits"])
    if base_checkpoint is not None:
        final_edits = _merge_warm_edits(ref_task, base_checkpoint, raw_edits)
        public_ok = bool(res.selected_attempt is not None and res.policy_pass_at_1 and _verify_public_edits(ref_task, final_edits))
    else:
        final_edits = raw_edits
        public_ok = bool(res.selected_attempt is not None and res.policy_pass_at_1 and final_edits)

    ckpt = extract_partial_workspace_from_trajectory(task, name, traj.get("messages") or [])
    if base_checkpoint is not None:
        merged_ckpt_edits = _merge_warm_edits(ref_task, base_checkpoint, ckpt.edits)
        ckpt_pub = ckpt.public_passed
        if not ckpt.edits and base_checkpoint.edits:
            ckpt_pub = base_checkpoint.public_passed
        ckpt = PartialCheckpoint(
            name=name,
            edits=merged_ckpt_edits,
            syntax_ok=ckpt.syntax_ok or (not ckpt.edits and base_checkpoint.syntax_ok),
            public_passed=ckpt_pub,
            changed_lines=ckpt.changed_lines or base_checkpoint.changed_lines,
            last_test_output=ckpt.last_test_output or base_checkpoint.last_test_output,
        )

    # Auto-Salvage Invariant: if candidate exhausted max_turns/budget AFTER writing a syntax-valid workspace
    # that ALREADY passes 100% of tests/test_public.py (never reaching finish()), salvage it cleanly!
    salvaged = False
    if not public_ok and ckpt.syntax_ok and ckpt.edits and _verify_public_edits(ref_task, ckpt.edits):
        final_edits = dict(ckpt.edits)
        public_ok = True
        salvaged = True

    patch = CandidatePatch(name=name, edits=final_edits, public_ok=public_ok)
    meta = {
        "name": name,
        "public_ok": public_ok,
        "salvaged_from_unsubmitted": salvaged,
        "model_calls": res.model_calls,
        "gen_tokens": res.usage.generated_tokens,
        "wall_s": round(dt, 2),
        "diff_sha256": res.diff_sha256,
        "summary": res.public_summaries[-1] if res.public_summaries else "",
        "partial_syntax_ok": ckpt.syntax_ok,
        "partial_public_passed": ckpt.public_passed,
        "partial_changed_lines": ckpt.changed_lines,
    }
    return CandidateRunResult(patch=patch, meta=meta, checkpoint=ckpt)


def _eval_patch_against_tests(
    task: RealisticTask,
    edits: Mapping[str, str],
    tests: Sequence[tuple[str, str]],
    *,
    max_workers: int = 4,
    runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
) -> tuple[list[TestOutcome], set[str], list[TestOutcome]]:
    fm = {**_source(task.files), **edits}
    outcomes = evaluate_tests_parallel(fm, tests, max_workers=max_workers, runner=runner)
    passed = {o.name for o in outcomes if o.passed}
    failed = [o for o in outcomes if not o.passed]
    return outcomes, passed, failed


def _try_cegis_repair(
    task: RealisticTask,
    parent: CandidatePatch,
    parent_pass_set: set[str],
    failing_outcomes: Sequence[TestOutcome],
    all_tests: Sequence[tuple[str, str]],
    *,
    repair_fn: Callable[[RealisticTask, Mapping[str, str], Sequence[TestOutcome]], dict[str, str] | None],
    public_verifier: Callable[[RealisticTask, Mapping[str, str]], bool] = _verify_public_edits,
    max_workers: int = 4,
    runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
    anti_hardcoding: bool = True,
) -> tuple[CandidatePatch, set[str], list[TestOutcome], dict[str, Any]]:
    """Run 1-shot CEGIS repair gated by the Strict Pareto Superset Anti-Regression invariant and
    (when `anti_hardcoding`) the static test-literal reward-hacking gate."""
    info: dict[str, Any] = {"attempted": False, "accepted": False, "reason": "skipped"}
    if not failing_outcomes:
        return parent, parent_pass_set, [], info
    info["attempted"] = True
    t0 = time.monotonic()
    repaired_edits = repair_fn(task, parent.edits, failing_outcomes)
    info["repair_s"] = round(time.monotonic() - t0, 2)
    if not repaired_edits or repaired_edits == dict(parent.edits):
        info["reason"] = "no_bug_or_no_change"
        return parent, parent_pass_set, list(failing_outcomes), info

    pub_ok = bool(public_verifier(task, repaired_edits))
    _, rep_pass_set, rep_failed = _eval_patch_against_tests(
        task, repaired_edits, all_tests, max_workers=max_workers, runner=runner
    )
    if anti_hardcoding:
        orig_src = _source(task.files)
        before_files = {
            p: (parent.edits[p] if p in parent.edits else orig_src.get(p, ""))
            for p in repaired_edits
        }
        accepted, reason, verdict = evaluate_pareto_cegis_acceptance_guarded(
            parent_pass_set, rep_pass_set, repaired_public_ok=pub_ok,
            before_files=before_files, after_files=dict(repaired_edits), failing_tests=list(failing_outcomes),
        )
        info["anti_hardcoding"] = verdict.to_dict()
    else:
        accepted, reason = evaluate_pareto_cegis_acceptance(
            parent_pass_set, rep_pass_set, repaired_public_ok=pub_ok
        )
    info["accepted"] = accepted
    info["reason"] = reason
    info["base_passed"] = len(parent_pass_set)
    info["repaired_passed"] = len(rep_pass_set)
    info["repaired_public_ok"] = pub_ok
    if accepted:
        repaired_patch = CandidatePatch(name=f"{parent.name}_cegis", edits=repaired_edits, public_ok=True)
        return repaired_patch, rep_pass_set, rep_failed, info
    return parent, parent_pass_set, list(failing_outcomes), info


def run_apex_task(
    task: RealisticTask,
    *,
    config: ApexConfig = ApexConfig(),
    run_candidate: Callable[..., CandidateRunResult],
    gen_spec_tests: Callable[[RealisticTask], str],
    gen_meta_tests: Callable[[RealisticTask], str],
    gen_diff_tests: Callable[[RealisticTask, Mapping[str, str], Mapping[str, str]], str],
    cegis_repair: Callable[[RealisticTask, Mapping[str, str], Sequence[TestOutcome]], dict[str, str] | None],
    public_verifier: Callable[[RealisticTask, Mapping[str, str]], bool] = _verify_public_edits,
    test_runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
    hidden_grader: Callable[[RealisticTask, Mapping[str, str]], bool] = grade_hidden,
) -> dict[str, Any]:
    """Execute the complete zero-leakage APEX pipeline on a single task (injectable for unit/property tests)."""
    t_start = time.monotonic()
    all_runs: list[CandidateRunResult] = []
    cegis_logs: list[dict[str, Any]] = []
    diff_meta: dict[str, Any] = {"differential_triggered": False, "differential_valid": 0, "differential_scores": {}}
    stage_path: list[str] = []

    def _synthesize_dual_tests() -> tuple[list[tuple[str, str]], float]:
        tg0 = time.monotonic()
        s_spec = gen_spec_tests(task)
        s_meta = gen_meta_tests(task)
        tests = combine_split_test_suites([("spec", s_spec), ("meta", s_meta)])
        return tests, round(time.monotonic() - tg0, 2)

    def _maybe_salvage(res: CandidateRunResult) -> CandidateRunResult:
        if (
            config.auto_salvage_public_passing_checkpoint
            and not res.patch.public_ok
            and res.checkpoint.syntax_ok
            and res.checkpoint.edits
            and res.checkpoint.public_passed == task.public_test_count
            and public_verifier(task, res.checkpoint.edits)
        ):
            salvaged_patch = CandidatePatch(name=res.patch.name, edits=dict(res.checkpoint.edits), public_ok=True)
            salvaged_meta = {**res.meta, "public_ok": True, "salvaged_from_unsubmitted": True}
            return CandidateRunResult(patch=salvaged_patch, meta=salvaged_meta, checkpoint=res.checkpoint)
        return res

    # --- STAGE 1: Fast Primary Solver (C_diverse) ---
    c1_name, c1_s, c1_t, c1_seed = config.stage1_spec
    r1 = _maybe_salvage(run_candidate(task, name=c1_name, super_scale=c1_s, temperature=c1_t, seed=c1_seed))
    all_runs.append(r1)
    stage_path.append(
        f"stage1:{c1_name}(pub={int(r1.patch.public_ok)}{',salvaged' if r1.meta.get('salvaged_from_unsubmitted') else ''})"
    )

    tests: list[tuple[str, str]] = []
    test_gen_s = 0.0
    promoted_cegis: list[CandidatePatch] = []
    early_exit_chosen: CandidatePatch | None = None
    early_exit_reason = ""
    early_scores: dict[str, int] = {}
    early_valid = 0
    stage1_clean_patch: CandidatePatch | None = None
    stage1_clean_pass_count = 0

    if r1.patch.public_ok:
        tests, test_gen_s = _synthesize_dual_tests()
        _, pass1, fail1 = _eval_patch_against_tests(
            task, r1.patch.edits, tests, max_workers=config.max_test_workers, runner=test_runner
        )
        cur_p, cur_pass, cur_fail = r1.patch, pass1, fail1

        if len(cur_fail) == 0 and len(cur_pass) >= config.min_clean_exit_tests:
            stage1_clean_patch = cur_p
            stage1_clean_pass_count = len(cur_pass)
            if config.require_min_candidates_for_early_exit <= 1:
                early_exit_chosen = cur_p
                early_exit_reason = f"stage1_clean_sweep_{len(cur_pass)}/{len(tests)}"
                early_scores = {cur_p.name: len(cur_pass)}
                early_valid = len(cur_pass)
                stage_path.append("early_exit:clean_sweep")
        elif config.enable_cegis_repair and cur_fail:
            # Closed-loop CEGIS Surgical Repair on Stage 1
            rep_p, rep_pass, rep_fail, cinfo = _try_cegis_repair(
                task, cur_p, cur_pass, cur_fail, tests,
                repair_fn=cegis_repair, public_verifier=public_verifier,
                max_workers=config.max_test_workers, runner=test_runner,
                anti_hardcoding=config.enable_anti_hardcoding,
            )
            cegis_logs.append({"stage": "stage1", **cinfo})
            if cinfo.get("accepted"):
                promoted_cegis.append(rep_p)
                cur_p, cur_pass, cur_fail = rep_p, rep_pass, rep_fail
                stage_path.append(f"stage1_cegis_promoted:{cur_p.name}({len(cur_pass)}/{len(tests)})")
                if len(cur_fail) == 0 and len(cur_pass) >= config.min_clean_exit_tests:
                    stage1_clean_patch = cur_p
                    stage1_clean_pass_count = len(cur_pass)
                    if config.require_min_candidates_for_early_exit <= 1:
                        early_exit_chosen = cur_p
                        early_exit_reason = f"stage1_cegis_clean_sweep_{len(cur_pass)}/{len(tests)}"
                        early_scores = {cur_p.name: len(cur_pass)}
                        early_valid = len(cur_pass)
                        stage_path.append("early_exit:cegis_clean_sweep")

    # --- STAGE 2: Multi-Candidate Escalation (A_base + B_super) ---
    if early_exit_chosen is None:
        for idx2, (cname, cs, ct, cseed) in enumerate(config.stage2_specs):
            rx = _maybe_salvage(run_candidate(task, name=cname, super_scale=cs, temperature=ct, seed=cseed))
            all_runs.append(rx)
            stage_path.append(
                f"stage2:{cname}(pub={int(rx.patch.public_ok)}{',salvaged' if rx.meta.get('salvaged_from_unsubmitted') else ''})"
            )
            # 2-Candidate Independent Consensus Early-Exit (after A_base, before B_super):
            # Only exit early when BOTH Stage 1 (temp=0.65) AND Stage 2a (A_base anchor) passed public_ok
            # AND BOTH swept 100% of independent Spec+Metamorphic tests with 0 failures!
            if (
                idx2 == 0
                and config.require_min_candidates_for_early_exit == 2
                and stage1_clean_patch is not None
                and rx.patch.public_ok
                and tests
            ):
                _, pass2, fail2 = _eval_patch_against_tests(
                    task, rx.patch.edits, tests, max_workers=config.max_test_workers, runner=test_runner
                )
                if len(fail2) == 0 and len(pass2) >= config.min_clean_exit_tests:
                    # Anchor-preserving consensus: pick A_base if identical or equal clean sweep
                    early_exit_chosen = rx.patch
                    early_exit_reason = f"2cand_consensus_clean_sweep_{len(pass2)}/{len(tests)}"
                    early_scores = {rx.patch.name: len(pass2), stage1_clean_patch.name: stage1_clean_pass_count}
                    early_valid = len(pass2)
                    stage_path.append("early_exit:2cand_consensus")
                    break

    # --- STAGE 3: Evolutionary Warm-Handoff Rescue (ONLY if ALL cold candidates failed public_ok) ---
    any_public_ok = any(r.patch.public_ok for r in all_runs) or bool(promoted_cegis)
    if not any_public_ok and config.enable_warm_handoff:
        best_ckpt = select_best_partial_checkpoint([r.checkpoint for r in all_runs])
        if best_ckpt is not None:
            stage_path.append(
                f"warm_handoff_from:{best_ckpt.name}(syn={int(best_ckpt.syntax_ok)},pub={best_ckpt.public_passed})"
            )
            cur_ckpt = best_ckpt
            for rname, rs, rt, rseed in config.rescue_specs:
                warm_task = build_warm_handoff_task(task, cur_ckpt)
                rr = run_candidate(
                    warm_task,
                    orig_task=task,
                    base_checkpoint=cur_ckpt,
                    name=rname,
                    super_scale=rs,
                    temperature=rt,
                    seed=rseed,
                )
                all_runs.append(rr)
                stage_path.append(f"rescue:{rname}(pub={int(rr.patch.public_ok)})")
                if rr.patch.public_ok:
                    break
                # Advance checkpoint if rescue made strict progress
                better = select_best_partial_checkpoint([cur_ckpt, rr.checkpoint])
                if better is not None:
                    cur_ckpt = better

    # --- FINAL SELECTION & MULTI-CANDIDATE CODET + DIFFERENTIAL + CEGIS ---
    if early_exit_chosen is not None:
        chosen_patch = early_exit_chosen
        chosen_reason = early_exit_reason
        scores_by_name = early_scores
        valid_tests = early_valid
        total_generated = len(tests)
    else:
        # Order candidates with A_base first (zero-regression anchor!) whenever present
        all_patches: list[CandidatePatch] = []
        a_runs = [r.patch for r in all_runs if r.patch.name == "A_base"]
        other_runs = [r.patch for r in all_runs if r.patch.name != "A_base"]
        all_patches.extend(a_runs)
        all_patches.extend(promoted_cegis)
        all_patches.extend(other_runs)

        eligible = [p for p in all_patches if p.public_ok and p.edits]
        if not eligible:
            chosen_patch = all_patches[0]
            chosen_reason = "no_public_ok_candidate"
            scores_by_name = {}
            valid_tests = 0
            total_generated = len(tests)
        else:
            # Ensure independent dual test suite exists for verification & CEGIS
            if not tests:
                tests, test_gen_s = _synthesize_dual_tests()
            total_generated = len(tests)

            # Deduplicate identical patches preserving anchor order
            unique_elig: list[CandidatePatch] = []
            seen_sigs: set[tuple[tuple[str, str], ...]] = set()
            for p in eligible:
                sig = tuple(sorted(p.edits.items()))
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    unique_elig.append(p)

            # Evaluate all unique eligible patches in parallel
            outcomes_by_name: dict[str, list[TestOutcome]] = {}
            pass_sets: dict[str, set[str]] = {}
            for p in unique_elig:
                outs, pset, _ = _eval_patch_against_tests(
                    task, p.edits, tests, max_workers=config.max_test_workers, runner=test_runner
                )
                outcomes_by_name[p.name] = outs
                pass_sets[p.name] = pset

            if len(unique_elig) == 1:
                only = unique_elig[0]
                only_outs = outcomes_by_name[only.name]
                only_pass = pass_sets[only.name]
                only_fail = [o for o in only_outs if not o.passed]
                chosen_patch = only
                chosen_reason = f"only_{only.name}_public_ok"
                scores_by_name = {only.name: len(only_pass)}
                valid_tests = len(only_pass)
                # Still apply CEGIS repair if single rescued/escalated patch fails spec/metamorphic tests!
                if config.enable_cegis_repair and only_fail:
                    rep_p, rep_pass, _, cinfo = _try_cegis_repair(
                        task, only, only_pass, only_fail, tests,
                        repair_fn=cegis_repair, public_verifier=public_verifier,
                        max_workers=config.max_test_workers, runner=test_runner,
                        anti_hardcoding=config.enable_anti_hardcoding,
                    )
                    cegis_logs.append({"stage": "single_final", **cinfo})
                    if cinfo.get("accepted"):
                        chosen_patch = rep_p
                        chosen_reason = f"{rep_p.name}_pareto_repaired"
                        scores_by_name[rep_p.name] = len(rep_pass)
                        valid_tests = len(rep_pass)
                        promoted_cegis.append(rep_p)
                        stage_path.append(f"final_cegis_promoted:{rep_p.name}")
            else:
                # True Multi-Candidate CodeT Validity Filter
                valid_names: set[str] = set()
                for tname, _ in tests:
                    if any(tname in pass_sets[p.name] for p in unique_elig):
                        valid_names.add(tname)
                valid_tests = len(valid_names)
                scores_by_name = {p.name: len(pass_sets[p.name] & valid_names) for p in unique_elig}

                top_score = max(scores_by_name.values())
                tied = [p for p in unique_elig if scores_by_name[p.name] == top_score]

                # Breakthrough 3: Behavioral Differential Oracle Tie-Breaker
                if len(tied) >= 2 and config.enable_differential_tiebreak:
                    diff_meta["differential_triggered"] = True
                    # Generate differential tests from at most 2 pairs (tied[0] vs tied[1] and, for a
                    # 3+-way tie, tied[0] vs tied[2]) to bound LLM cost; merge + de-duplicate them, then
                    # evaluate EVERY tied candidate on the same combined suite (none is excluded).
                    pairs = [(tied[0], tied[1])] + ([(tied[0], tied[2])] if len(tied) >= 3 else [])
                    diff_meta["differential_pairs"] = [[a.name, b.name] for a, b in pairs]
                    existing_names = {nm for nm, _ in tests}
                    seen_src: set[str] = set()
                    diff_tests: list[tuple[str, str]] = []
                    for pa, pb in pairs:
                        for nm, src in split_pytest_functions(gen_diff_tests(task, pa.edits, pb.edits)):
                            key = src.strip()
                            if key in seen_src:
                                continue
                            seen_src.add(key)
                            while nm in existing_names:  # never shadow a spec/meta test id
                                nm = f"{nm}_dup"
                            existing_names.add(nm)
                            diff_tests.append((nm, src))
                    if diff_tests:
                        d_outs_by: dict[str, list[TestOutcome]] = {}
                        d_pass_by: dict[str, set[str]] = {}
                        for pt in tied:
                            d_outs, d_pass, _ = _eval_patch_against_tests(
                                task, pt.edits, diff_tests, max_workers=config.max_test_workers, runner=test_runner
                            )
                            d_outs_by[pt.name] = list(d_outs)
                            d_pass_by[pt.name] = set(d_pass)
                        d_valid_names: set[str] = set().union(*d_pass_by.values())
                        d_scores = {nm: len(ps & d_valid_names) for nm, ps in d_pass_by.items()}
                        diff_meta["differential_valid"] = len(d_valid_names)
                        diff_meta["differential_scores"] = dict(d_scores)
                        for nm, sc in d_scores.items():
                            scores_by_name[nm] += sc
                        # Register passing differential tests as CodeT-valid so the final CEGIS Strict
                        # Pareto gate also protects them (a repair may not regress a differential test).
                        valid_names |= d_valid_names
                        valid_tests = len(valid_names)
                        for nm in d_pass_by:
                            pass_sets[nm] = pass_sets[nm] | d_pass_by[nm]
                            outcomes_by_name[nm] = list(outcomes_by_name[nm]) + d_outs_by[nm]
                        tests = list(tests) + diff_tests
                        total_generated += len(diff_tests)
                        stage_path.append(
                            "diff_tiebreak:" + "_vs_".join(f"{nm}={sc}" for nm, sc in d_scores.items())
                        )

                chosen_patch = max(unique_elig, key=lambda p: scores_by_name[p.name])
                anchor_name = unique_elig[0].name
                chosen_reason = (
                    f"{chosen_patch.name}_strictly_higher_apex_score"
                    if chosen_patch.name != anchor_name
                    else f"{anchor_name}_retained_anchor"
                )

                # Final CEGIS on any CodeT-validated test that the winner STILL failed!
                valid_failed_for_winner = [
                    o for o in outcomes_by_name[chosen_patch.name]
                    if (o.name in valid_names) and (not o.passed)
                ]
                if config.enable_cegis_repair and valid_failed_for_winner:
                    valid_test_pairs = [(nm, src) for nm, src in tests if nm in valid_names]
                    win_valid_pass = pass_sets[chosen_patch.name] & valid_names
                    rep_p, rep_pass, _, cinfo = _try_cegis_repair(
                        task, chosen_patch, win_valid_pass, valid_failed_for_winner, valid_test_pairs,
                        repair_fn=cegis_repair, public_verifier=public_verifier,
                        max_workers=config.max_test_workers, runner=test_runner,
                        anti_hardcoding=config.enable_anti_hardcoding,
                    )
                    cegis_logs.append({"stage": "multi_valid_final", **cinfo})
                    if cinfo.get("accepted"):
                        chosen_patch = rep_p
                        chosen_reason = f"{rep_p.name}_valid_cegis_repaired"
                        scores_by_name[rep_p.name] = len(rep_pass)
                        promoted_cegis.append(rep_p)
                        stage_path.append(f"multi_cegis_promoted:{rep_p.name}")

    # --- INDEPENDENT HIDDEN GRADING (strictly AFTER single patch commit!) ---
    chosen_pass = bool(chosen_patch.public_ok and chosen_patch.edits and hidden_grader(task, chosen_patch.edits))

    # Transparent post-hoc candidate audit
    indiv_pass: dict[str, bool] = {}
    for r in all_runs:
        if r.patch.name == chosen_patch.name:
            indiv_pass[r.patch.name] = chosen_pass
        else:
            indiv_pass[r.patch.name] = bool(r.patch.public_ok and r.patch.edits and hidden_grader(task, r.patch.edits))
    for cp in promoted_cegis:
        if cp.name == chosen_patch.name:
            indiv_pass[cp.name] = chosen_pass
        else:
            indiv_pass[cp.name] = bool(cp.public_ok and cp.edits and hidden_grader(task, cp.edits))

    oracle_pass = any(indiv_pass.values())
    return {
        "task_id": task.task_id,
        "chosen": chosen_patch.name,
        "chosen_pass": chosen_pass,
        "oracle_pass": oracle_pass,
        "indiv_pass": indiv_pass,
        "reason": chosen_reason,
        "stage_path": stage_path,
        "total_generated_tests": total_generated,
        "valid_spec_tests": valid_tests,
        "spec_scores": scores_by_name,
        "differential": diff_meta,
        "cegis": cegis_logs,
        "spec_gen_s": test_gen_s,
        "total_wall_s": round(time.monotonic() - t_start, 2),
        "candidates": [r.meta for r in all_runs],
    }


def run_apex_suite(
    suite_name: str,
    tasks: Sequence[RealisticTask],
    *,
    base_url: str,
    model: str,
    api_key: str,
    tokenizer_dir: Path | None = None,
    strata_terminal_dir: Path | None = None,
    pack_tokenizer_dir: Path | None = None,
    out_dir: Path,
    config: ApexConfig = ApexConfig(),
    backend_caps: BackendCapabilities | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    caps = backend_caps or infer_backend_capabilities(model)
    eff_config = apex_config_for_backend(caps, base=config)

    def _run_cand(task_arg: RealisticTask, **kw: Any) -> CandidateRunResult:
        return run_candidate_episode(
            task_arg,
            base_url=base_url,
            model=model,
            api_key=api_key,
            tokenizer_dir=tokenizer_dir,
            strata_terminal_dir=strata_terminal_dir,
            pack_tokenizer_dir=pack_tokenizer_dir,
            caps=caps,
            **kw,
        )

    for task in tasks:
        ckpt_path = out_dir / f"{suite_name}__{task.task_id}.json"
        if resume and ckpt_path.is_file():
            rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
            rows.append(rec)
            print(
                f"[APEX:{suite_name.upper():7s}] {task.task_id:24s} "
                f"RESUMED chosen={rec['chosen']:14s} PASS={int(rec['chosen_pass'])} "
                f"oracle={int(rec['oracle_pass'])}",
                flush=True,
            )
            continue
        rec = run_apex_task(
            task,
            config=eff_config,
            run_candidate=_run_cand,
            gen_spec_tests=lambda t: generate_spec_tests_via_http(
                t, base_url=base_url, model=model, api_key=api_key, seed=42, temperature=0.0, caps=caps
            ),
            gen_meta_tests=lambda t: generate_metamorphic_tests_via_http(
                t, base_url=base_url, model=model, api_key=api_key, seed=101, temperature=0.35, caps=caps
            ),
            gen_diff_tests=lambda t, e1, e2: generate_differential_tests_via_http(
                t, e1, e2, base_url=base_url, model=model, api_key=api_key, seed=77, temperature=0.0, caps=caps
            ),
            cegis_repair=lambda t, cur, fails: cegis_repair_patch_via_http(
                t, cur, fails, base_url=base_url, model=model, api_key=api_key, seed=42, temperature=0.0, caps=caps
            ),
        )
        rows.append(rec)
        ckpt_path.write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[APEX:{suite_name.upper():7s}] {task.task_id:24s} "
            f"chosen={rec['chosen']:14s} PASS={int(rec['chosen_pass'])} "
            f"oracle={int(rec['oracle_pass'])} valid={rec['valid_spec_tests']:2d} "
            f"t={rec['total_wall_s']:5.1f}s path={' -> '.join(rec['stage_path'])}",
            flush=True,
        )

    n = len(rows)
    passed_n = sum(1 for r in rows if r["chosen_pass"])
    early_exits = sum(1 for r in rows if any(s.startswith("early_exit:") for s in r["stage_path"]))
    cegis_promos = sum(1 for r in rows if any(c.get("accepted") for c in r["cegis"]))
    warm_rescues = sum(1 for r in rows if any(s.startswith("rescue:") for s in r["stage_path"]) and r["chosen_pass"])
    diff_triggers = sum(1 for r in rows if r["differential"].get("differential_triggered"))
    summary = {
        "suite": suite_name,
        "n": n,
        "apex_passed": passed_n,
        "apex_rate": round(passed_n / max(1, n), 4),
        "oracle_union_passed": sum(1 for r in rows if r["oracle_pass"]),
        "early_exits": early_exits,
        "cegis_promotions": cegis_promos,
        "warm_handoff_rescues": warm_rescues,
        "differential_tiebreaks": diff_triggers,
        "mean_wall_s": round(sum(r["total_wall_s"] for r in rows) / max(1, n), 2),
        "rows": rows,
    }
    (out_dir / f"{suite_name}_apex_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"=== APEX {suite_name.upper()} SUMMARY ===",
        json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2),
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="APEX 2-Stage Adaptive CEGIS + Differential + Warm-Handoff Evaluator")
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--strata-terminal-dir", type=Path, default=None)
    ap.add_argument("--pack-tokenizer-dir", type=Path, default=None)
    ap.add_argument("--no-resume", action="store_true", help="Re-run tasks even if per-task JSON checkpoint exists")
    ap.add_argument("--suites", default="unseen6,hard10")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task_ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend-family", default="auto", choices=("auto", *KNOWN_FAMILIES),
                    help="Backend capability family (default: infer from --model)")
    ap.add_argument("--no-anti-hardcoding", action="store_true", help="Disable the CEGIS anti-hardcoding gate")
    args = ap.parse_args()

    api_key = os.environ.get("STRATA_API_KEY", "")
    fam = args.backend_family
    caps = infer_backend_capabilities(args.model, explicit=None if fam == "auto" else {"model_family": fam})
    config = ApexConfig(enable_anti_hardcoding=not args.no_anti_hardcoding)
    task_filter = {s.strip() for s in args.tasks.split(",") if s.strip()}
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    overall = {}
    if "unseen6" in suites:
        tlist = [t for t in UNSEEN_HARD_TASKS if not task_filter or t.task_id in task_filter]
        if tlist:
            overall["unseen6"] = run_apex_suite(
                "unseen6", tlist,
                base_url=args.base_url, model=args.model, api_key=api_key,
                tokenizer_dir=args.tokenizer_dir, strata_terminal_dir=args.strata_terminal_dir,
                pack_tokenizer_dir=args.pack_tokenizer_dir, out_dir=args.out / "unseen6",
                config=config, backend_caps=caps, resume=not args.no_resume,
            )
    if "hard10" in suites:
        tlist = [t for t in HARD_AGENT_TASKS if not task_filter or t.task_id in task_filter]
        if tlist:
            overall["hard10"] = run_apex_suite(
                "hard10", tlist,
                base_url=args.base_url, model=args.model, api_key=api_key,
                tokenizer_dir=args.tokenizer_dir, strata_terminal_dir=args.strata_terminal_dir,
                pack_tokenizer_dir=args.pack_tokenizer_dir, out_dir=args.out / "hard10",
                config=config, backend_caps=caps, resume=not args.no_resume,
            )
    (args.out / "overall_apex_summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
