"""Live End-to-End Method 1 Runner: Zero-Leakage 3-Candidate CodeT-Lite Cross-Verification on Hikari.

For each task in `unseen6` / `hard10`:
  1. Generates 3 diverse candidates via Strata's 0ms per-request `super_scale` switching (0 extra VRAM):
       - A_base:    T=2, super_scale=0.0, temp=0.0, seed=42  (zero-regression anchor)
       - B_super:   T=2, super_scale=1.0, temp=0.0, seed=42  (lightweight 4.1 MB v2_pure_shexp_r32)
       - C_diverse: T=2, super_scale=0.0, temp=0.65, seed=101 (temperature diversity branch)
  2. Never exposes hidden tests. Synthesizes independent spec-property pytest tests strictly from
     `docs/spec.md` + initial pre-edit skeletons + `tests/test_public.py` (never showing candidate diffs!).
  3. Runs CodeT validity filter + strict anti-regression selection (`select_best_candidate_codet`).
  4. Grades ONLY the selected patch against hidden tests (`policy_pass_at_1`), while also logging
     individual candidate hidden pass rates for transparent ablation vs Oracle Union.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from .bench_hard_eval import HARD_AGENT_TASKS
from .bench_realistic import RealisticTask, _run_real_pytest, grade_hidden
from .bench_unseen_hard import UNSEEN_HARD_TASKS
from .cross_verify_plugin import (
    CandidatePatch,
    generate_spec_tests_via_http,
    select_best_candidate_codet,
)
from .hikari_option_a_live import StrataHTTPBackend
from .option_a_harness import Arm, run_option_a_arm


def _run_candidate(
    task: RealisticTask,
    *,
    name: str,
    base_url: str,
    model: str,
    api_key: str,
    tokenizer_dir: Path,
    strata_terminal_dir: Path,
    pack_tokenizer_dir: Path,
    super_scale: float,
    temperature: float,
    seed: int,
) -> tuple[CandidatePatch, dict[str, Any]]:
    extra = {"loop_passes": 2, "loop_cd_omega": 0.0, "super_scale": float(super_scale)}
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

    def _capture_only(t: RealisticTask, edits: dict[str, str]) -> bool:
        captured["edits"] = dict(edits)
        return True  # Defer hidden grading until AFTER cross-verification commits a single patch!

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
    )
    dt = time.monotonic() - t0
    public_ok = bool(res.selected_attempt is not None and res.policy_pass_at_1 and captured["edits"])
    patch = CandidatePatch(name=name, edits=dict(captured["edits"]), public_ok=public_ok)
    meta = {
        "name": name,
        "public_ok": public_ok,
        "model_calls": res.model_calls,
        "gen_tokens": res.usage.generated_tokens,
        "wall_s": round(dt, 2),
        "diff_sha256": res.diff_sha256,
        "summary": res.public_summaries[-1] if res.public_summaries else "",
    }
    return patch, meta


def run_suite_codet(
    suite_name: str,
    tasks: list[RealisticTask],
    *,
    base_url: str,
    model: str,
    api_key: str,
    tokenizer_dir: Path,
    strata_terminal_dir: Path,
    pack_tokenizer_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    cand_specs = [
        ("A_base", 0.0, 0.0, 42),
        ("B_super", 1.0, 0.0, 42),
        ("C_diverse", 0.0, 0.65, 101),
    ]

    for task in tasks:
        t_start = time.monotonic()
        patches: list[CandidatePatch] = []
        cand_metas: list[dict[str, Any]] = []
        for cname, s_scale, temp, seed in cand_specs:
            p, m = _run_candidate(
                task,
                name=cname,
                base_url=base_url,
                model=model,
                api_key=api_key,
                tokenizer_dir=tokenizer_dir,
                strata_terminal_dir=strata_terminal_dir,
                pack_tokenizer_dir=pack_tokenizer_dir,
                super_scale=s_scale,
                temperature=temp,
                seed=seed,
            )
            patches.append(p)
            cand_metas.append(m)

        # Synthesize independent spec-property tests ONLY when >=2 distinct public_ok patches exist
        elig_sigs = {
            tuple(sorted(p.edits.items())) for p in patches if p.public_ok and p.edits
        }
        gen_src = ""
        gen_dt = 0.0
        if len(elig_sigs) >= 2:
            tg0 = time.monotonic()
            s1 = generate_spec_tests_via_http(task, base_url=base_url, model=model, api_key=api_key, seed=42, temperature=0.0)
            s2 = generate_spec_tests_via_http(task, base_url=base_url, model=model, api_key=api_key, seed=101, temperature=0.5)
            # Combine both generated suites under distinct function names to prevent collisions
            s2_renamed = s2.replace("def test_", "def test_v2_")
            gen_src = s1 + "\n\n" + s2_renamed
            gen_dt = round(time.monotonic() - tg0, 2)

        decision = select_best_candidate_codet(task, patches, gen_src)
        chosen_patch = patches[decision.chosen_index]
        chosen_pass = bool(chosen_patch.public_ok and chosen_patch.edits and grade_hidden(task, chosen_patch.edits))

        # Audit each individual candidate's hidden pass rate strictly AFTER selection for transparent comparison
        indiv_pass: dict[str, bool] = {}
        for p in patches:
            if p.name == chosen_patch.name:
                indiv_pass[p.name] = chosen_pass
            else:
                indiv_pass[p.name] = bool(p.public_ok and p.edits and grade_hidden(task, p.edits))
        oracle_pass = any(indiv_pass.values())

        rec = {
            "task_id": task.task_id,
            "chosen": decision.chosen_name,
            "chosen_pass": chosen_pass,
            "oracle_pass": oracle_pass,
            "indiv_pass": indiv_pass,
            "reason": decision.reason,
            "total_generated_tests": decision.total_generated,
            "valid_spec_tests": decision.valid_tests,
            "spec_scores": decision.scores_by_name,
            "spec_gen_s": gen_dt,
            "total_wall_s": round(time.monotonic() - t_start, 2),
            "candidates": cand_metas,
        }
        rows.append(rec)
        (out_dir / f"{suite_name}__{task.task_id}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[CODET:{suite_name.upper():7s}] {task.task_id:24s} "
            f"chosen={decision.chosen_name:9s} PASS={int(chosen_pass)} "
            f"(A={int(indiv_pass['A_base'])}, B={int(indiv_pass['B_super'])}, C={int(indiv_pass['C_diverse'])}, "
            f"oracle={int(oracle_pass)}) valid={decision.valid_tests:2d} scores={decision.scores_by_name} "
            f"reason={decision.reason} t={rec['total_wall_s']:.1f}s",
            flush=True,
        )

    n = len(rows)
    summary = {
        "suite": suite_name,
        "n": n,
        "codet_passed": sum(1 for r in rows if r["chosen_pass"]),
        "codet_rate": round(sum(1 for r in rows if r["chosen_pass"]) / max(1, n), 4),
        "A_base_passed": sum(1 for r in rows if r["indiv_pass"]["A_base"]),
        "B_super_passed": sum(1 for r in rows if r["indiv_pass"]["B_super"]),
        "C_diverse_passed": sum(1 for r in rows if r["indiv_pass"]["C_diverse"]),
        "oracle_union_passed": sum(1 for r in rows if r["oracle_pass"]),
        "reversals_vs_A": [r["task_id"] for r in rows if r["indiv_pass"]["A_base"] and not r["chosen_pass"]],
        "recoveries_vs_A": [r["task_id"] for r in rows if not r["indiv_pass"]["A_base"] and r["chosen_pass"]],
        "mean_wall_s": round(sum(r["total_wall_s"] for r in rows) / max(1, n), 2),
        "rows": rows,
    }
    (out_dir / f"{suite_name}_codet_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== CODET {suite_name.upper()} SUMMARY ===", json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Method 1: Zero-Leakage 3-Candidate CodeT Cross-Verification Evaluator")
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--strata-terminal-dir", type=Path, required=True)
    ap.add_argument("--pack-tokenizer-dir", type=Path, required=True)
    ap.add_argument("--suites", default="unseen6,hard10")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    api_key = os.environ.get("STRATA_API_KEY", "")
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    overall = {}
    if "unseen6" in suites:
        overall["unseen6"] = run_suite_codet(
            "unseen6", list(UNSEEN_HARD_TASKS),
            base_url=args.base_url, model=args.model, api_key=api_key,
            tokenizer_dir=args.tokenizer_dir, strata_terminal_dir=args.strata_terminal_dir,
            pack_tokenizer_dir=args.pack_tokenizer_dir, out_dir=args.out / "unseen6",
        )
    if "hard10" in suites:
        overall["hard10"] = run_suite_codet(
            "hard10", list(HARD_AGENT_TASKS),
            base_url=args.base_url, model=args.model, api_key=api_key,
            tokenizer_dir=args.tokenizer_dir, strata_terminal_dir=args.strata_terminal_dir,
            pack_tokenizer_dir=args.pack_tokenizer_dir, out_dir=args.out / "hard10",
        )
    (args.out / "overall_codet_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
