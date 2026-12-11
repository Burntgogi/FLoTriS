"""Blind HeldOut50 Multi-File Python Agent Benchmark, Manifest, and Paired Evaluator.

Combines 50 brand-new multi-file Python tasks created blind to `flotris_q4` v1.3:
  - Part A (25 tasks, `ho_01_*` .. `ho_25_*`): `fn_adapter.bench_heldout50_a.HELDOUT50_A`
  - Part B (25 tasks, `ho_26_*` .. `ho_50_*`): `fn_adapter.bench_heldout50_b.HELDOUT50_B`

Zero overlap with `Hard16` (`Bench-Hard 10` + `Unseen-Hard 6`). Provides:
  - Deterministic SHA-256 suite & item-ID manifest freezing (`compute_heldout50_manifest`),
  - Exact two-sided binomial McNemar paired significance test (`exact_mcnemar_two_sided`),
  - Apples-to-apples paired live evaluator (`A_anchor + Auto-Salvage` vs `flotris_q4` v1.3)
    with per-task JSONL checkpointing, resume support, and index sharding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .backend_capabilities import infer_backend_capabilities, sanitize_chat_payload
from .bench_realistic import HIDDEN, PUBLIC, RealisticTask, _run_real_pytest, _source
from .cross_verify_plugin import cegis_repair_patch_via_http
from .flotris_core import Ledger
from .http_security import safe_urlopen
from .flotris_q4 import (
    Q4KPlanConfig,
    run_q4_oracle_gated_kplan,
    synthesize_oracle_first_suite_via_http,
)
from .hikari_option_a_live import StrataHTTPBackend

HARD16_IDS: frozenset[str] = frozenset(
    {
        "exact_poly_gcd",
        "dijkstra_k_shortest",
        "lzw_bitpack_codec",
        "raft_log_compaction",
        "earley_cfg_parser",
        "b_tree_split_merge",
        "scc_condensation_dag",
        "two_sat_implication",
        "mvcc_ssi_scheduler",
        "regex_nfa_equiv",
        "interval_dp_rollback",
        "sliding_quantile_heap",
        "rational_rref_solver",
        "register_alloc_spill",
        "cron_dst_planner",
        "persistent_range_sum",
    }
)


def load_heldout50_tasks() -> tuple[RealisticTask, ...]:
    """Load and validate the combined 50-task HeldOut50 suite."""
    from .bench_heldout50_a import HELDOUT50_A
    from .bench_heldout50_b import HELDOUT50_B

    tasks = (*HELDOUT50_A, *HELDOUT50_B)
    ids = [t.task_id for t in tasks]
    if len(ids) != len(set(ids)):
        dups = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"Duplicate task IDs in HeldOut50: {dups}")
    overlap = sorted(HARD16_IDS.intersection(ids))
    if overlap:
        raise ValueError(f"HeldOut50 overlaps with Hard16: {overlap}")
    return tasks


def _task_digest(task: RealisticTask) -> str:
    payload = {
        "task_id": task.task_id,
        "family": task.family,
        "prompt": task.prompt,
        "files": {k: task.files[k] for k in sorted(task.files)},
        "hidden_test": task.hidden_test,
        "reference_edits": {k: task.reference_edits[k] for k in sorted(task.reference_edits)},
        "public_test_count": task.public_test_count,
        "hidden_test_count": task.hidden_test_count,
        "split": task.split,
        "max_turns": task.max_turns,
        "max_turn_tokens": task.max_turn_tokens,
        "total_gen_token_budget": task.total_gen_token_budget,
        "total_prefill_token_budget": task.total_prefill_token_budget,
        "total_tool_call_budget": task.total_tool_call_budget,
        "wall_clock_budget_s": task.wall_clock_budget_s,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_heldout50_manifest(
    tasks: Sequence[RealisticTask] | None = None,
    *,
    frozen_solver_commit: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic SHA-256 manifest for HeldOut50."""
    suite = tuple(tasks) if tasks is not None else load_heldout50_tasks()
    ids = [t.task_id for t in suite]
    per_task = [
        {
            "index": idx,
            "task_id": t.task_id,
            "public_test_count": t.public_test_count,
            "hidden_test_count": t.hidden_test_count,
            "sha256": _task_digest(t),
        }
        for idx, t in enumerate(suite)
    ]
    item_ids_sha256 = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    suite_sha256 = hashlib.sha256(
        json.dumps(per_task, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "suite": "HeldOut50",
        "version": "1.0",
        "count": len(suite),
        "hard16_overlap": len(HARD16_IDS.intersection(ids)),
        "frozen_solver_commit": frozen_solver_commit,
        "item_ids_sha256": item_ids_sha256,
        "suite_sha256": suite_sha256,
        "tasks": per_task,
    }


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b=rescues, c=reversals)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant pair counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def grade_hidden(task: RealisticTask, edits: Mapping[str, str], *, timeout_s: float = 20.0) -> dict[str, Any]:
    """Grade candidate edits strictly against `task.hidden_test` in real pytest."""
    if not edits:
        return {
            "passed": False,
            "exit_code": -1,
            "passed_count": 0,
            "failed_count": task.hidden_test_count,
            "collected": 0,
            "reason": "empty_edits",
        }
    try:
        pr = _run_real_pytest(
            {**_source(task.files), **edits},
            {HIDDEN: task.hidden_test},
            timeout_s=timeout_s,
        )
        ok = bool(
            pr.exit_code == 0
            and pr.collected == task.hidden_test_count
            and pr.passed_count == task.hidden_test_count
        )
        return {
            "passed": ok,
            "exit_code": pr.exit_code,
            "passed_count": pr.passed_count,
            "failed_count": pr.failed_count,
            "collected": pr.collected,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "exit_code": 124,
            "passed_count": 0,
            "failed_count": task.hidden_test_count,
            "collected": 0,
            "reason": "timeout",
        }
    except Exception as exc:
        return {
            "passed": False,
            "exit_code": -2,
            "passed_count": 0,
            "failed_count": task.hidden_test_count,
            "collected": 0,
            "reason": f"error:{type(exc).__name__}",
        }


def summarize_paired_results(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact paired statistics for `A_anchor + Auto-Salvage` vs `flotris_q4` v1.3."""
    n = len(records)
    anchor_strict = 0
    anchor_hidden = 0
    v13_hidden = 0
    both_pass = 0
    both_fail = 0
    b_rescues = 0  # anchor fail -> v1.3 pass
    c_reversals = 0  # anchor pass -> v1.3 fail
    escalated = 0
    promoted = 0
    wall_total = 0.0
    gpu_total = 0.0
    anchor_wall_total = 0.0
    rescued_ids: list[str] = []
    reversed_ids: list[str] = []
    promoted_ids: list[str] = []

    for r in records:
        a_ok = bool(r.get("anchor_hidden_passed"))
        v_ok = bool(r.get("v13_hidden_passed"))
        attempts = r.get("attempts") or []
        a_strict_pub = bool(attempts and attempts[0].get("strict_public_ok"))
        if a_strict_pub and a_ok:
            anchor_strict += 1
        if a_ok:
            anchor_hidden += 1
        if v_ok:
            v13_hidden += 1
        if a_ok and v_ok:
            both_pass += 1
        elif (not a_ok) and v_ok:
            b_rescues += 1
            rescued_ids.append(str(r.get("task_id")))
        elif a_ok and (not v_ok):
            c_reversals += 1
            reversed_ids.append(str(r.get("task_id")))
        else:
            both_fail += 1
        if r.get("escalated"):
            escalated += 1
        if r.get("chosen") and r.get("chosen") != "A_anchor":
            promoted += 1
            promoted_ids.append(str(r.get("task_id")))
        led = r.get("ledger") or {}
        wall_total += float(led.get("wall_s", r.get("wall_s", 0.0)) or 0.0)
        gpu_total += float(led.get("gpu_s", 0.0) or 0.0)
        if attempts:
            anchor_wall_total += float(attempts[0].get("wall_s", 0.0) or 0.0)

    p_val = exact_mcnemar_two_sided(b_rescues, c_reversals)
    net_gain = b_rescues - c_reversals
    if net_gain > 0 and p_val < 0.05 and c_reversals == 0:
        verdict = "PASS_SIGNIFICANT_ZERO_REVERSAL"
    elif net_gain > 0 and p_val < 0.05:
        verdict = "PASS_SIGNIFICANT"
    elif net_gain > 0:
        verdict = "POSITIVE_NOT_SIGNIFICANT"
    elif net_gain == 0:
        verdict = "NO_GAIN_ENFORCE_DELETION_RULE"
    else:
        verdict = "REGRESSION_ENFORCE_DELETION_RULE"

    return {
        "n_tasks": n,
        "anchor_strict_hidden_passed": anchor_strict,
        "anchor_salvage_hidden_passed": anchor_hidden,
        "anchor_salvage_rate": round(anchor_hidden / n, 4) if n else 0.0,
        "v13_hidden_passed": v13_hidden,
        "v13_rate": round(v13_hidden / n, 4) if n else 0.0,
        "paired_table": {
            "both_pass": both_pass,
            "b_rescues_anchor_fail_v13_pass": b_rescues,
            "c_reversals_anchor_pass_v13_fail": c_reversals,
            "both_fail": both_fail,
        },
        "net_gain_tasks": net_gain,
        "net_gain_pp": round(100.0 * net_gain / n, 2) if n else 0.0,
        "mcnemar_two_sided_p": round(p_val, 6),
        "escalated_count": escalated,
        "promoted_count": promoted,
        "rescued_task_ids": rescued_ids,
        "reversed_task_ids": reversed_ids,
        "promoted_task_ids": promoted_ids,
        "wall_s_total": round(wall_total, 2),
        "wall_s_mean": round(wall_total / n, 2) if n else 0.0,
        "gpu_s_total": round(gpu_total, 2),
        "gpu_s_mean": round(gpu_total / n, 2) if n else 0.0,
        "anchor_wall_s_mean": round(anchor_wall_total / n, 2) if n else 0.0,
        "overhead_vs_anchor": round(wall_total / anchor_wall_total, 3) if anchor_wall_total > 0 else 0.0,
        "verdict": verdict,
    }


def wait_until_slot_free(
    base_url: str,
    api_key: str,
    model: str,
    *,
    timeout_s: float = 180.0,
    poll_s: float = 3.0,
) -> None:
    """Wait until a `--max-queue 0` server slot accepts a tiny 1-token readiness probe."""
    deadline = time.monotonic() + timeout_s
    base_root = base_url.rstrip("/")
    if base_root.endswith("/v1"):
        base_root = base_root[:-3]
    url = base_root + "/v1/chat/completions"
    caps = infer_backend_capabilities(model)
    body, _ = sanitize_chat_payload(
        {
            "model": model,
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        caps,
    )
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    while True:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with safe_urlopen(req, timeout=20.0) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code not in (503, 429):
                raise
        except Exception:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Server slot at {base_url} remained busy for {timeout_s}s")
        time.sleep(poll_s)


def run_heldout50_paired_live(
    *,
    base_url: str,
    model: str,
    api_key: str,
    output_jsonl: Path,
    summary_json: Path,
    start_idx: int = 0,
    end_idx: int | None = None,
    task_ids: Sequence[str] | None = None,
    resume: bool = True,
    wait_slot: bool = True,
    anchor_seed: int = 42,
    config: Q4KPlanConfig = Q4KPlanConfig(),
) -> dict[str, Any]:
    """Run paired `A_anchor + Auto-Salvage` vs `flotris_q4` v1.3 evaluation on HeldOut50."""
    tasks = list(load_heldout50_tasks())
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]
    else:
        tasks = tasks[start_idx : (end_idx if end_idx is not None else len(tasks))]

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    done_by_id: dict[str, dict[str, Any]] = {}
    if resume and output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done_by_id[str(rec["task_id"])] = rec

    base_root = base_url.rstrip("/")
    if base_root.endswith("/v1"):
        base_root = base_root[:-3]

    if wait_slot:
        wait_until_slot_free(base_root, api_key, model)

    caps = infer_backend_capabilities(model)

    def make_backend(temp: float) -> StrataHTTPBackend:
        return StrataHTTPBackend(
            base_url=base_root,
            model=model,
            api_key=api_key,
            temperature=temp,
        )

    for idx, task in enumerate(tasks, 1):
        if task.task_id in done_by_id:
            print(f"[{idx}/{len(tasks)}] SKIP {task.task_id} (already in checkpoint)", flush=True)
            continue
        t0 = time.monotonic()
        led = Ledger()

        def _synth(t: RealisticTask) -> list[tuple[str, str]]:
            return synthesize_oracle_first_suite_via_http(
                t,
                base_url=base_root,
                model=model,
                api_key=api_key,
                seed=anchor_seed,
                temperature=0.0,
                caps=caps,
                ledger=led,
            )

        def _cegis(t: RealisticTask, cur_edits: Mapping[str, str], fails: Sequence[Any]) -> dict[str, str] | None:
            return cegis_repair_patch_via_http(
                t,
                cur_edits,
                fails,
                base_url=base_root,
                model=model,
                api_key=api_key,
                seed=anchor_seed,
                temperature=0.0,
                caps=caps,
            )

        res = run_q4_oracle_gated_kplan(
            task,
            make_backend,
            anchor_seed=anchor_seed,
            config=config,
            oracle_synth_fn=_synth,
            cegis_repair_fn=_cegis,
            ledger=led,
        )
        anchor_edits = res.get("anchor_edits") or {}
        chosen_edits = res.get("edits") or {}
        anchor_grade = grade_hidden(task, anchor_edits)
        if chosen_edits == anchor_edits:
            v13_grade = dict(anchor_grade)
        else:
            v13_grade = grade_hidden(task, chosen_edits)

        rec = {
            "task_id": task.task_id,
            "model": model,
            "chosen": res["chosen"],
            "reason": res["reason"],
            "escalated": res["escalated"],
            "anchor_public_ok": bool(res.get("anchor_public_ok")),
            "v13_public_ok": bool(res.get("public_ok")),
            "anchor_hidden_passed": bool(anchor_grade["passed"]),
            "v13_hidden_passed": bool(v13_grade["passed"]),
            "anchor_hidden": anchor_grade,
            "v13_hidden": v13_grade,
            "oracle_passed": res["oracle_passed"],
            "oracle_total": res["oracle_total"],
            "attempts": res["attempts"],
            "cegis": res["cegis"],
            "ledger": res["ledger"],
            "wall_s": round(time.monotonic() - t0, 2),
        }
        with output_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            fh.flush()
        done_by_id[task.task_id] = rec
        ordered = [done_by_id[t.task_id] for t in tasks if t.task_id in done_by_id]
        summary = summarize_paired_results(ordered)
        summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(
            f"[{idx}/{len(tasks)}] {task.task_id}: anchor={int(rec['anchor_hidden_passed'])} "
            f"v13={int(rec['v13_hidden_passed'])} chosen={rec['chosen']} "
            f"ora={rec['oracle_passed']}/{rec['oracle_total']} wall={rec['wall_s']}s | "
            f"running A={summary['anchor_salvage_hidden_passed']}/{summary['n_tasks']} "
            f"v13={summary['v13_hidden_passed']}/{summary['n_tasks']} "
            f"(b={summary['paired_table']['b_rescues_anchor_fail_v13_pass']}, "
            f"c={summary['paired_table']['c_reversals_anchor_pass_v13_fail']}, "
            f"p={summary['mcnemar_two_sided_p']})",
            flush=True,
        )

    ordered = [done_by_id[t.task_id] for t in tasks if t.task_id in done_by_id]
    final_summary = summarize_paired_results(ordered)
    summary_json.write_text(json.dumps(final_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return final_summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HeldOut50 manifest and paired live evaluator.")
    p.add_argument("--write-manifest", type=Path, default=None, help="Write frozen SHA-256 manifest JSON.")
    p.add_argument("--solver-commit", type=str, default=None, help="Frozen solver commit SHA to embed in manifest.")
    p.add_argument("--eval-live", action="store_true", help="Run live paired evaluation on HeldOut50.")
    p.add_argument("--summarize-jsonl", type=Path, nargs="+", default=None, help="Summarize one or more JSONL outputs.")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:18086")
    p.add_argument("--model", type=str, default="")
    p.add_argument("--api-key", type=str, default="")
    p.add_argument("--output-jsonl", type=Path, default=Path("outputs/heldout50_v13_paired.jsonl"))
    p.add_argument("--summary-json", type=Path, default=Path("outputs/heldout50_v13_summary.json"))
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--end-idx", type=int, default=None)
    p.add_argument("--task-ids", type=str, nargs="*", default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-wait-slot", action="store_true")
    p.add_argument("--anchor-seed", type=int, default=42)
    p.add_argument(
        "--mode",
        choices=("auto_salvage", "experimental_v13"),
        default="auto_salvage",
        help="Execution profile: default 1.00x auto_salvage, or quarantined experimental_v13 self-oracle K-Plan.",
    )
    args = p.parse_args(argv)

    if args.write_manifest is not None:
        manifest = compute_heldout50_manifest(frozen_solver_commit=args.solver_commit)
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(
            f"Wrote manifest: count={manifest['count']} "
            f"item_ids_sha256={manifest['item_ids_sha256']} "
            f"suite_sha256={manifest['suite_sha256']}"
        )
        return 0

    if args.summarize_jsonl:
        by_id: dict[str, dict[str, Any]] = {}
        for path in args.summarize_jsonl:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                by_id[str(rec["task_id"])] = rec
        tasks = load_heldout50_tasks()
        ordered = [by_id[t.task_id] for t in tasks if t.task_id in by_id]
        summary = summarize_paired_results(ordered)
        if args.summary_json:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=True))
        return 0

    if args.eval_live:
        if not args.model:
            p.error("--model is required with --eval-live")
        api_key = args.api_key or os.environ.get("STRATA_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        cfg = Q4KPlanConfig.experimental_v13() if args.mode == "experimental_v13" else Q4KPlanConfig()
        summary = run_heldout50_paired_live(
            base_url=args.base_url,
            model=args.model,
            api_key=api_key,
            output_jsonl=args.output_jsonl,
            summary_json=args.summary_json,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            task_ids=args.task_ids,
            resume=not args.no_resume,
            wait_slot=not args.no_wait_slot,
            anchor_seed=args.anchor_seed,
            config=cfg,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=True))
        return 0

    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
