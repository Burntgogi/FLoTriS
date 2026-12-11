"""Live Hikari evaluation runner for Stock (T=1) vs Looped (T=2 / T=3 + LoopCD) & A-Harness.

Evaluates:
  - `direct8`: 8 non-thinking Direct coding regression guards (`enable_thinking=False`)
  - `hard10`: 10 genuinely hard algorithmic/systems multi-file agentic tasks (real pytest)
  - `realistic16`: Remaining 16 Bench-Realistic tasks (completing the 24-task baseline)
Records every observed failure permanently into `FailureRegistry` (JSONL) so every model
failure becomes a permanent regression test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from .bench_hard_eval import (
    DIRECT_REGRESSION_TASKS,
    HARD_AGENT_TASKS,
    DirectTask,
    grade_direct_response,
)
from .http_security import safe_urlopen
from .bench_realistic import HIDDEN, TASKS as REALISTIC_TASKS, _run_real_pytest, _source, grade_hidden
from .bench_unseen_hard import UNSEEN_HARD_TASKS
from .failure_registry import FailureCase, FailureRegistry
from .hikari_option_a_live import StrataHTTPBackend, first_window_tasks
from .option_a_harness import Arm, run_option_a_arm
from .train_coding_suite import TRAIN_CODING_TASKS


def run_direct_suite(
    base_url: str,
    model: str,
    *,
    api_key: str,
    model_config: dict[str, Any],
    registry: FailureRegistry,
    out_dir: Path,
    tasks: list[DirectTask] | None = None,
    max_tokens: int = 1024,
    seed: int = 42,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tasks = list(DIRECT_REGRESSION_TASKS) if tasks is None else tasks
    rows: list[dict[str, Any]] = []
    for task in tasks:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": task.prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": seed,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if extra_body:
            body.update(extra_body)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        with safe_urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        ch = data["choices"][0]
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "")
        finish_reason = str(ch.get("finish_reason") or "stop")
        usage = data.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        passed = bool(grade_direct_response(task, content))
        content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        row = {
            "task_id": task.task_id,
            "passed": passed,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "wall_clock_s": round(dt, 3),
            "content_sha256": content_sha256,
            "content_preview": content[:240],
        }
        rows.append(row)
        (out_dir / f"direct__{task.task_id}.json").write_text(
            json.dumps({**row, "content": content}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not passed:
            fclass = "direct_truncated" if finish_reason == "length" else "direct_wrong_code"
            registry.record(
                FailureCase.create(
                    suite="direct8",
                    task_id=task.task_id,
                    arm="direct",
                    model_config=model_config,
                    failure_class=fclass,
                    turn_count=1,
                    gen_tokens=comp_toks,
                    summary=f"direct failed ({finish_reason}); preview={content[:120]!r}",
                )
            )
        print(
            f"[DIRECT] {task.task_id:16s} pass={int(passed)} fin={finish_reason:6s} "
            f"tok={comp_toks:4d} t={dt:.2f}s",
            flush=True,
        )

    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    summary = {
        "suite": "direct8",
        "n": n,
        "passed": n_pass,
        "pass_rate": round(n_pass / n, 4) if n else 0.0,
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / n, 1) if n else 0.0,
        "mean_wall_s": round(sum(r["wall_clock_s"] for r in rows) / n, 2) if n else 0.0,
        "rows": rows,
    }
    (out_dir / "direct8_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _forensic_grade_hidden(task, edits: Mapping[str, str], capture: dict[str, Any]) -> bool:
    """Grade hidden tests and capture exact edited files & pytest failure output for failed cases."""
    import subprocess
    src = _source(task.files)
    if not edits or not edits.keys() <= src.keys():
        raise ValueError("expected a nonempty source diff")
    capture["edits"] = dict(edits)
    try:
        run = _run_real_pytest({**src, **edits}, {HIDDEN: task.hidden_test})
    except (TimeoutError, subprocess.TimeoutExpired):
        capture["hidden_ok"] = False
        capture["hidden_exit_code"] = -1
        capture["hidden_output"] = "hidden pytest timed out (30s limit)"
        return False
    ok = run.all_passed(task.hidden_test_count)
    capture["hidden_ok"] = bool(ok)
    if not ok:
        capture["hidden_exit_code"] = run.exit_code
        capture["hidden_passed_count"] = run.passed_count
        capture["hidden_collected"] = run.collected
        capture["hidden_output"] = run.output[-2500:]
    return ok


def run_agent_suite(
    suite_name: str,
    tasks: list,
    arms: list[Arm],
    backend: StrataHTTPBackend,
    *,
    model_config: dict[str, Any],
    registry: FailureRegistry,
    out_dir: Path,
    seed: int = 42,
    enable_scratch_python: bool = False,
    enable_spec_audit: bool = False,
    trajectories_path: Path | None = None,
) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {a.value: [] for a in arms}
    for task in tasks:
        for arm in arms:
            forensic: dict[str, Any] = {}
            traj: dict[str, Any] | None = {} if trajectories_path is not None else None
            res = run_option_a_arm(
                task,
                arm,
                backend,
                seed=seed,
                agent_options={},
                run_pytest=_run_real_pytest,
                hidden_grader=lambda t, ed, _cap=forensic: _forensic_grade_hidden(t, ed, _cap),
                enable_scratch_python=enable_scratch_python,
                enable_spec_audit=enable_spec_audit,
                trajectory_out=traj,
            )
            if trajectories_path is not None and traj:
                trajectories_path.parent.mkdir(parents=True, exist_ok=True)
                with trajectories_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps({**traj, "suite": suite_name, "model_config": model_config},
                                        ensure_ascii=False) + "\n")
            rec = asdict(res)
            rec["arm"] = res.arm.value
            by_arm[res.arm.value].append(rec)
            (out_dir / f"{suite_name}__{task.task_id}__{arm.value}.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if not res.policy_pass_at_1 and forensic:
                (out_dir / f"{suite_name}__{task.task_id}__{arm.value}__forensics.json").write_text(
                    json.dumps(forensic, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            last_sum = res.public_summaries[-1] if res.public_summaries else ""
            if not res.policy_pass_at_1:
                if "budget exhausted" in last_sum:
                    fclass = "budget_exhausted"
                elif "no complete submitted tool call" in last_sum:
                    fclass = "no_tool_call"
                elif res.selected_attempt is not None:
                    fclass = "hidden_test_failed"
                else:
                    fclass = "unsubmitted_or_public_failed"
                registry.record(
                    FailureCase.create(
                        suite=suite_name,
                        task_id=task.task_id,
                        arm=arm.value,
                        model_config=model_config,
                        failure_class=fclass,
                        turn_count=res.model_calls,
                        gen_tokens=res.usage.generated_tokens,
                        summary=last_sum[:240],
                    )
                )
            print(
                f"[{suite_name.upper():11s}] {task.task_id:24s} arm={arm.value:25s} "
                f"pass={int(res.policy_pass_at_1)} att={res.attempts} calls={res.model_calls:2d} "
                f"gen={res.usage.generated_tokens:5d} pre={res.usage.prefill_tokens:6d} "
                f"t={res.usage.wall_clock_s:5.1f}s acct={res.accounting_valid} sum={last_sum}",
                flush=True,
            )

    summary: dict[str, Any] = {"suite": suite_name, "model_config": model_config, "by_arm": {}}
    for arm_name, recs in by_arm.items():
        n = len(recs)
        n_pass = sum(1 for r in recs if r["policy_pass_at_1"])
        summary["by_arm"][arm_name] = {
            "n": n,
            "passed": n_pass,
            "pass_rate": round(n_pass / n, 4) if n else 0.0,
            "mean_gen_tokens": round(sum(r["usage"]["generated_tokens"] for r in recs) / n, 1) if n else 0.0,
            "mean_prefill_tokens": round(sum(r["usage"]["prefill_tokens"] for r in recs) / n, 1) if n else 0.0,
            "mean_wall_s": round(sum(r["usage"]["wall_clock_s"] for r in recs) / n, 2) if n else 0.0,
            "mean_model_calls": round(sum(r["model_calls"] for r in recs) / n, 2) if n else 0.0,
            "accounting_valid_all": all(r["accounting_valid"] for r in recs),
        }
    (out_dir / f"{suite_name}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Looped vs Stock Evaluation Runner for Hikari Strata")
    ap.add_argument("--base-url", default="http://127.0.0.1:18181")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--strata-terminal-dir", type=Path, required=True)
    ap.add_argument("--pack-tokenizer-dir", type=Path, required=True)
    ap.add_argument("--suites", default="direct8,hard10", help="Comma-separated: direct8,hard10,realistic16")
    ap.add_argument("--arms", default="base", help="Comma-separated Option A arms for agent suites")
    ap.add_argument("--tag", default="stock_T1", help="Model config tag (e.g. stock_T1, looped_T2, looped_T3_cd015)")
    ap.add_argument("--loop-passes", type=int, default=1)
    ap.add_argument("--loop-cd-omega", type=float, default=0.0)
    ap.add_argument("--send-loop-passes", action="store_true", help="Explicitly pass loop_passes/loop_cd_omega in agent requests")
    ap.add_argument("--direct-loop-passes", type=int, default=None, help="Optional explicit loop_passes for direct8 (None = auto-route)")
    ap.add_argument("--task-filter", default="", help="Optional comma-separated task_id subset")
    ap.add_argument("--enable-scratch-python", action="store_true", help="Enable sandboxed run_python self-test tool")
    ap.add_argument("--enable-spec-audit", action="store_true", help="Enable 1x edge-case spec self-audit nudge after first public pass")
    ap.add_argument("--save-trajectories", type=Path, default=None, help="Append full on-policy trajectories JSONL for RFT")
    ap.add_argument("--super-scale", type=float, default=None, help="Optional explicit super_scale for agent requests")
    ap.add_argument("--direct-super-scale", type=float, default=None, help="Optional explicit super_scale for direct8")
    ap.add_argument("--cvec-agent", choices=("default", "on", "off"), default="default", help="Per-request Strata cvec (experimental_speed_projection) for agent turns")
    ap.add_argument("--cvec-direct", choices=("default", "on", "off"), default="off", help="Per-request Strata cvec for direct8 (default off = bit-exact 0% regression)")
    ap.add_argument("--adaptive-error-boost", action="store_true", help="Boost loop_passes/super_scale on error/failure turns only")
    ap.add_argument("--error-boost-passes", type=int, default=3, help="loop_passes used on error turns when adaptive boost enabled")
    ap.add_argument("--error-super-scale", type=float, default=None, help="super_scale used on error turns when adaptive boost enabled")
    ap.add_argument("--retry-super-scale", type=float, default=None, help="super_scale used on selective-retry attempt 2")
    ap.add_argument("--retry-loop-passes", type=int, default=None, help="loop_passes used on selective-retry attempt 2")
    ap.add_argument("--error-cd-omega", type=float, default=0.0, help="loop_cd_omega used on error turns when adaptive boost enabled")
    ap.add_argument("--temperature", type=float, default=None, help="Optional temperature override for agent rollout sampling")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("STRATA_API_KEY", "")
    model_config = {
        "tag": args.tag,
        "loop_passes": int(args.loop_passes),
        "loop_cd_omega": float(args.loop_cd_omega),
        "super_scale": args.super_scale,
        "adaptive_error_boost": bool(args.adaptive_error_boost),
        "error_boost_passes": int(args.error_boost_passes),
        "error_super_scale": args.error_super_scale,
        "retry_super_scale": args.retry_super_scale,
        "retry_loop_passes": args.retry_loop_passes,
        "enable_spec_audit": bool(args.enable_spec_audit),
        "error_cd_omega": float(args.error_cd_omega),
        "quant": "IQ3_S",
    }
    registry = FailureRegistry(args.registry)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    arms = [Arm(a.strip()) for a in args.arms.split(",") if a.strip()]
    task_filter = {t.strip() for t in args.task_filter.split(",") if t.strip()}

    agent_extra: dict[str, Any] = {}
    if args.send_loop_passes:
        agent_extra["loop_passes"] = int(args.loop_passes)
        agent_extra["loop_cd_omega"] = float(args.loop_cd_omega)
    if args.super_scale is not None:
        agent_extra["super_scale"] = float(args.super_scale)
    if args.cvec_agent != "default":
        agent_extra["experimental_speed_projection"] = (args.cvec_agent == "on")
    if args.temperature is not None:
        agent_extra["temperature"] = float(args.temperature)

    backend = StrataHTTPBackend(
        args.base_url,
        args.model,
        tokenizer_dir=args.tokenizer_dir,
        strata_terminal_dir=args.strata_terminal_dir,
        pack_tokenizer_dir=args.pack_tokenizer_dir,
        api_key=api_key,
        extra_body=agent_extra,
        adaptive_error_boost=bool(args.adaptive_error_boost),
        base_agent_passes=int(args.loop_passes),
        error_boost_passes=int(args.error_boost_passes),
        error_super_scale=args.error_super_scale,
        retry_super_scale=args.retry_super_scale,
        retry_loop_passes=args.retry_loop_passes,
        error_cd_omega=float(args.error_cd_omega),
    )

    overall: dict[str, Any] = {"model_config": model_config, "suites": {}}
    if "direct8" in suites:
        dtasks = [t for t in DIRECT_REGRESSION_TASKS if not task_filter or t.task_id in task_filter]
        d_extra: dict[str, Any] = {}
        if args.direct_loop_passes is not None:
            d_extra["loop_passes"] = int(args.direct_loop_passes)
        if args.direct_super_scale is not None:
            d_extra["super_scale"] = float(args.direct_super_scale)
        if args.cvec_direct != "default":
            d_extra["experimental_speed_projection"] = (args.cvec_direct == "on")
        overall["suites"]["direct8"] = run_direct_suite(
            args.base_url, args.model, api_key=api_key,
            model_config=model_config, registry=registry, out_dir=args.out,
            tasks=dtasks, seed=args.seed, extra_body=d_extra or None,
        )
    if "hard10" in suites:
        htasks = [t for t in HARD_AGENT_TASKS if not task_filter or t.task_id in task_filter]
        overall["suites"]["hard10"] = run_agent_suite(
            "hard10", htasks, arms, backend,
            model_config=model_config, registry=registry, out_dir=args.out, seed=args.seed,
            enable_scratch_python=args.enable_scratch_python, enable_spec_audit=args.enable_spec_audit,
            trajectories_path=args.save_trajectories,
        )
    if "realistic16" in suites:
        first_ids = {t.task_id for t in first_window_tasks()}
        rem = [t for t in REALISTIC_TASKS if t.task_id not in first_ids and (not task_filter or t.task_id in task_filter)]
        overall["suites"]["realistic16"] = run_agent_suite(
            "realistic16", rem, arms, backend,
            model_config=model_config, registry=registry, out_dir=args.out, seed=args.seed,
            enable_scratch_python=args.enable_scratch_python, enable_spec_audit=args.enable_spec_audit,
            trajectories_path=args.save_trajectories,
        )
    if "unseen6" in suites:
        utasks = [t for t in UNSEEN_HARD_TASKS if not task_filter or t.task_id in task_filter]
        overall["suites"]["unseen6"] = run_agent_suite(
            "unseen6", utasks, arms, backend,
            model_config=model_config, registry=registry, out_dir=args.out, seed=args.seed,
            enable_scratch_python=args.enable_scratch_python, enable_spec_audit=args.enable_spec_audit,
            trajectories_path=args.save_trajectories,
        )
    if "train30" in suites:
        ttasks = [t for t in TRAIN_CODING_TASKS if not task_filter or t.task_id in task_filter]
        overall["suites"]["train30"] = run_agent_suite(
            "train30", ttasks, arms, backend,
            model_config=model_config, registry=registry, out_dir=args.out, seed=args.seed,
            enable_scratch_python=args.enable_scratch_python, enable_spec_audit=args.enable_spec_audit,
            trajectories_path=args.save_trajectories,
        )

    if args.adaptive_error_boost or args.retry_super_scale is not None:
        overall["adaptive_stats"] = dict(backend.adaptive_stats)
    (args.out / "overall_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== OVERALL SUMMARY ===", flush=True)
    print(json.dumps(overall, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
