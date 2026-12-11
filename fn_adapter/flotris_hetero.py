"""v0.4.0 Heterogeneous Cross-Model Oracle Verification (`flotris_hetero`).

Motivation (from blind HeldOut50 50/50 paired evaluation in v0.3.0):
  - Same-model self-generated `Oracle-First` suites triggered 34/50 escalations where
    28/34 (82.4%) were false alarms on already-passing anchor solutions, yielding b=0, c=0
    at 3.33x GPU cost.
  - `flotris_hetero` decouples oracle synthesis from the student model: an independent
    external model family (or human/CI test author) supplies spec-only pytest suites built
    strictly from public artifacts (`docs/spec.md` + skeleton + `tests/test_public.py`) with
    zero access to candidate edits or `hidden_test`.

Provides:
  - `export_public_only_specs(tasks)`: physically strips `hidden_test` and `reference_edits`
    so an external oracle author is provably blind to ground-truth tests/solutions.
  - `sanitize_external_oracle_suite(tests)`: AST-enforced hygiene filter blocking private
    `core` imports, dangerous OS/network calls, syntax errors, and malformed names.
  - `load_oracle_bundle` / `save_oracle_bundle`: deterministic JSON bundle with SHA-256 hash.
  - `summarize_hetero_vs_anchor`: exact paired McNemar stats PLUS oracle precision/false-alarm
    escalation diagnostics (`false_alarm_rate`, `true_fail_recall`, `rescue_rate`).
  - CLI (`python -m fn_adapter.flotris_hetero`): export public-only specs, audit an oracle
    bundle, or run paired live evaluation (`A_anchor + Auto-Salvage` vs `Heterogeneous Oracle
    K-Plan` vs optional `Same-Model Self-Oracle` control).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .backend_capabilities import infer_backend_capabilities
from .bench_heldout50 import (
    exact_mcnemar_two_sided,
    grade_hidden,
    wait_until_slot_free,
)
from .bench_realistic import PUBLIC, RealisticTask
from .cross_verify_plugin import cegis_repair_patch_via_http, split_pytest_functions
from .flotris_core import Ledger
from .flotris_q4 import (
    Q4KPlanConfig,
    run_q4_oracle_gated_kplan,
    synthesize_oracle_first_suite_via_http,
)
from .hikari_option_a_live import StrataHTTPBackend

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "core",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "ctypes",
        "shutil",
        "os",
        "pathlib",
    }
)


def export_public_only_specs(tasks: Sequence[RealisticTask]) -> list[dict[str, Any]]:
    """Strip `hidden_test` and `reference_edits` completely for provably blind oracle synthesis."""
    exported: list[dict[str, Any]] = []
    for t in tasks:
        pub_files = {
            k: v
            for k, v in sorted(t.files.items())
            if k == "docs/spec.md" or k == PUBLIC or k.startswith("src/")
        }
        exported.append(
            {
                "task_id": t.task_id,
                "prompt": t.prompt,
                "public_test_count": t.public_test_count,
                "files": pub_files,
            }
        )
    return exported


def _violates_oracle_hygiene(src: str) -> str | None:
    """Return a rejection reason if an external oracle test violates AST hygiene rules."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return f"syntax_error:{exc.msg}"

    test_defs = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    if not test_defs:
        return "no_test_function"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORTS:
                    return f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in _FORBIDDEN_IMPORTS:
                return f"forbidden_import:{root}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "exec", "eval", "__import__", "compile"):
                return f"forbidden_call:{node.func.id}"
    return None


def sanitize_external_oracle_source(code: str) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Split a pytest module into standalone functions and drop any failing AST hygiene checks."""
    raw_fns = split_pytest_functions(code)
    accepted: list[tuple[str, str]] = []
    rejected: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for name, fn_src in raw_fns:
        if name in seen_names:
            rejected.append({"name": name, "reason": "duplicate_name"})
            continue
        reason = _violates_oracle_hygiene(fn_src)
        if reason is not None:
            rejected.append({"name": name, "reason": reason})
            continue
        seen_names.add(name)
        accepted.append((name, fn_src))
    return accepted, rejected


def build_oracle_bundle(
    *,
    suite: str,
    oracle_author: str,
    oracles_by_task: Mapping[str, str | Sequence[tuple[str, str]]],
) -> dict[str, Any]:
    """Build a sanitized, SHA-256-sealed heterogeneous oracle bundle."""
    cleaned: dict[str, list[dict[str, str]]] = {}
    rejected_summary: dict[str, list[dict[str, str]]] = {}
    total_tests = 0
    for tid in sorted(oracles_by_task):
        entry = oracles_by_task[tid]
        if isinstance(entry, str):
            acc, rej = sanitize_external_oracle_source(entry)
        else:
            acc, rej = [], []
            for nm, src in entry:
                reason = _violates_oracle_hygiene(src)
                if reason is None:
                    acc.append((nm, src))
                else:
                    rej.append({"name": nm, "reason": reason})
        cleaned[tid] = [{"name": nm, "source": src} for nm, src in acc]
        total_tests += len(acc)
        if rej:
            rejected_summary[tid] = rej
    digest = hashlib.sha256(
        json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "format": "flotris_hetero_oracle_bundle_v1",
        "suite": suite,
        "oracle_author": oracle_author,
        "task_count": len(cleaned),
        "total_oracle_tests": total_tests,
        "bundle_sha256": digest,
        "oracles": cleaned,
        "rejected": rejected_summary,
    }


def load_oracle_bundle(path: Path) -> dict[str, list[tuple[str, str]]]:
    """Load and re-validate a heterogeneous oracle bundle into `{task_id: [(name, src), ...]}`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("oracles") or {}
    out: dict[str, list[tuple[str, str]]] = {}
    for tid, items in raw.items():
        pairs: list[tuple[str, str]] = []
        for item in items:
            nm = str(item["name"])
            src = str(item["source"])
            if _violates_oracle_hygiene(src) is None:
                pairs.append((nm, src))
        out[str(tid)] = pairs
    return out


def summarize_hetero_results(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize paired `A_anchor + Auto-Salvage` vs `Heterogeneous Oracle K-Plan` outcomes + oracle precision."""
    n = len(records)
    anchor_strict = 0
    anchor_salv = 0
    hetero_pass = 0
    b_rescues = 0
    c_reversals = 0
    both_pass = 0
    both_fail = 0

    escalated = 0
    false_alarm_esc = 0  # escalated even though A_anchor already passed hidden tests
    true_fail_esc = 0  # escalated on an A_anchor hidden failure
    missed_fail = 0  # did NOT escalate on an A_anchor hidden failure
    promoted = 0
    rescued_ids: list[str] = []
    reversed_ids: list[str] = []
    false_alarm_ids: list[str] = []
    wall_total = 0.0
    anchor_wall_total = 0.0

    # Optional same-model self-oracle comparison metrics when recorded alongside hetero run
    self_esc = 0
    self_false_alarm = 0

    for r in records:
        a_ok = bool(r.get("anchor_hidden_passed"))
        h_ok = bool(r.get("hetero_hidden_passed"))
        attempts = r.get("attempts") or []
        if attempts and attempts[0].get("strict_public_ok") and a_ok:
            anchor_strict += 1
        if a_ok:
            anchor_salv += 1
        if h_ok:
            hetero_pass += 1
        if a_ok and h_ok:
            both_pass += 1
        elif (not a_ok) and h_ok:
            b_rescues += 1
            rescued_ids.append(str(r["task_id"]))
        elif a_ok and (not h_ok):
            c_reversals += 1
            reversed_ids.append(str(r["task_id"]))
        else:
            both_fail += 1

        esc = bool(r.get("escalated"))
        if esc:
            escalated += 1
            if a_ok:
                false_alarm_esc += 1
                false_alarm_ids.append(str(r["task_id"]))
            else:
                true_fail_esc += 1
        elif not a_ok:
            missed_fail += 1

        if r.get("chosen") and r.get("chosen") != "A_anchor":
            promoted += 1

        led = r.get("ledger") or {}
        wall_total += float(led.get("wall_s", r.get("wall_s", 0.0)) or 0.0)
        if attempts:
            anchor_wall_total += float(attempts[0].get("wall_s", 0.0) or 0.0)

        sc = r.get("self_oracle_control")
        if isinstance(sc, Mapping):
            if sc.get("would_escalate"):
                self_esc += 1
                if a_ok:
                    self_false_alarm += 1

    p_salv = exact_mcnemar_two_sided(anchor_salv - anchor_strict, 0)
    p_hetero = exact_mcnemar_two_sided(b_rescues, c_reversals)
    net_gain = b_rescues - c_reversals
    false_alarm_rate = round(false_alarm_esc / escalated, 4) if escalated else 0.0
    total_anchor_fails = n - anchor_salv
    true_fail_recall = round(true_fail_esc / total_anchor_fails, 4) if total_anchor_fails else 1.0

    if net_gain > 0 and p_hetero < 0.05 and c_reversals == 0:
        verdict = "HETERO_PASS_SIGNIFICANT_ZERO_REVERSAL"
    elif net_gain > 0 and c_reversals == 0:
        verdict = "HETERO_POSITIVE_ZERO_REVERSAL"
    elif net_gain > 0:
        verdict = "HETERO_POSITIVE_WITH_REVERSALS"
    elif net_gain == 0:
        verdict = "HETERO_NO_GAIN"
    else:
        verdict = "HETERO_REGRESSION"

    out: dict[str, Any] = {
        "n_tasks": n,
        "anchor_strict_hidden_passed": anchor_strict,
        "anchor_salvage_hidden_passed": anchor_salv,
        "anchor_salvage_rate": round(anchor_salv / n, 4) if n else 0.0,
        "auto_salvage_vs_strict_p": round(p_salv, 6),
        "hetero_hidden_passed": hetero_pass,
        "hetero_rate": round(hetero_pass / n, 4) if n else 0.0,
        "paired_table": {
            "both_pass": both_pass,
            "b_rescues": b_rescues,
            "c_reversals": c_reversals,
            "both_fail": both_fail,
        },
        "net_gain_tasks": net_gain,
        "net_gain_pp": round(100.0 * net_gain / n, 2) if n else 0.0,
        "mcnemar_two_sided_p": round(p_hetero, 6),
        "oracle_diagnostics": {
            "escalated_count": escalated,
            "false_alarm_escalations": false_alarm_esc,
            "false_alarm_rate": false_alarm_rate,
            "true_fail_escalations": true_fail_esc,
            "missed_failures": missed_fail,
            "true_fail_recall": true_fail_recall,
            "promoted_count": promoted,
            "false_alarm_task_ids": false_alarm_ids,
        },
        "rescued_task_ids": rescued_ids,
        "reversed_task_ids": reversed_ids,
        "wall_s_total": round(wall_total, 2),
        "wall_s_mean": round(wall_total / n, 2) if n else 0.0,
        "anchor_wall_s_mean": round(anchor_wall_total / n, 2) if n else 0.0,
        "overhead_vs_anchor": round(wall_total / anchor_wall_total, 3) if anchor_wall_total > 0 else 0.0,
        "verdict": verdict,
    }
    if self_esc > 0 or any("self_oracle_control" in r for r in records):
        out["self_oracle_control_diagnostics"] = {
            "would_escalate_count": self_esc,
            "false_alarm_escalations": self_false_alarm,
            "false_alarm_rate": round(self_false_alarm / self_esc, 4) if self_esc else 0.0,
        }
    return out


def _load_suite_tasks(suite_name: str) -> tuple[RealisticTask, ...]:
    if suite_name == "cross_oracle12":
        from .bench_cross_oracle12 import CROSS_ORACLE12_TASKS

        return CROSS_ORACLE12_TASKS
    if suite_name == "heldout50":
        from .bench_heldout50 import load_heldout50_tasks

        return load_heldout50_tasks()
    raise ValueError(f"Unknown suite: {suite_name}")


def run_hetero_paired_live(
    *,
    suite: str,
    oracle_bundle_path: Path,
    base_url: str,
    model: str,
    api_key: str,
    output_jsonl: Path,
    summary_json: Path,
    also_measure_self_oracle_false_alarm: bool = True,
    resume: bool = True,
    wait_slot: bool = True,
    anchor_seed: int = 42,
    config: Q4KPlanConfig | None = None,
) -> dict[str, Any]:
    """Run paired `A_anchor + Auto-Salvage` vs `v0.4.0 Heterogeneous Cross-Model Oracle K-Plan`."""
    tasks = list(_load_suite_tasks(suite))
    bundle = load_oracle_bundle(oracle_bundle_path)
    cfg = config if config is not None else Q4KPlanConfig.external_oracle_kplan()

    base_root = base_url.rstrip("/")
    if base_root.endswith("/v1"):
        base_root = base_root[:-3]

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    done_by_id: dict[str, dict[str, Any]] = {}
    if resume and output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rec = json.loads(line)
                done_by_id[str(rec["task_id"])] = rec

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
            print(f"[{idx}/{len(tasks)}] SKIP {task.task_id}", flush=True)
            continue
        t0 = time.monotonic()
        led = Ledger()
        ext_oracles = bundle.get(task.task_id) or []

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
            config=cfg,
            oracle_tests=ext_oracles,
            cegis_repair_fn=_cegis,
            ledger=led,
        )
        anchor_edits = res.get("anchor_edits") or {}
        chosen_edits = res.get("edits") or {}
        anchor_grade = grade_hidden(task, anchor_edits)
        hetero_grade = dict(anchor_grade) if chosen_edits == anchor_edits else grade_hidden(task, chosen_edits)

        # Optional head-to-head diagnostic: score the SAME anchor edits with Qwen4's own self-oracle
        # to measure false-alarm escalation rate side-by-side (does NOT affect hetero timing/ledger!).
        self_ctrl: dict[str, Any] | None = None
        if also_measure_self_oracle_false_alarm and res.get("anchor_public_ok") and anchor_edits:
            try:
                from .flotris_q4 import run_oracle_suite

                self_tests = synthesize_oracle_first_suite_via_http(
                    task,
                    base_url=base_root,
                    model=model,
                    api_key=api_key,
                    seed=anchor_seed,
                    temperature=0.0,
                    caps=caps,
                )
                sv, _ = run_oracle_suite(task, anchor_edits, self_tests)
                s_rate = (sv.passed_count / sv.total_count) if sv.total_count > 0 else 1.0
                self_ctrl = {
                    "oracle_passed": sv.passed_count,
                    "oracle_total": sv.total_count,
                    "oracle_rate": round(s_rate, 3),
                    "would_escalate": bool(sv.total_count > 0 and s_rate < 0.95),
                }
            except Exception as exc:
                self_ctrl = {"error": type(exc).__name__, "would_escalate": False}

        rec: dict[str, Any] = {
            "task_id": task.task_id,
            "model": model,
            "chosen": res["chosen"],
            "reason": res["reason"],
            "escalated": res["escalated"],
            "anchor_public_ok": bool(res.get("anchor_public_ok")),
            "hetero_public_ok": bool(res.get("public_ok")),
            "anchor_hidden_passed": bool(anchor_grade["passed"]),
            "hetero_hidden_passed": bool(hetero_grade["passed"]),
            "anchor_hidden": anchor_grade,
            "hetero_hidden": hetero_grade,
            "oracle_passed": res["oracle_passed"],
            "oracle_total": res["oracle_total"],
            "attempts": res["attempts"],
            "cegis": res["cegis"],
            "ledger": res["ledger"],
            "wall_s": round(time.monotonic() - t0, 2),
        }
        if self_ctrl is not None:
            rec["self_oracle_control"] = self_ctrl

        with output_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            fh.flush()
        done_by_id[task.task_id] = rec
        ordered = [done_by_id[t.task_id] for t in tasks if t.task_id in done_by_id]
        summary = summarize_hetero_results(ordered)
        summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(
            f"[{idx}/{len(tasks)}] {task.task_id}: anchor={int(rec['anchor_hidden_passed'])} "
            f"hetero={int(rec['hetero_hidden_passed'])} chosen={rec['chosen']} "
            f"ext_ora={rec['oracle_passed']}/{rec['oracle_total']} wall={rec['wall_s']}s | "
            f"running A={summary['anchor_salvage_hidden_passed']}/{summary['n_tasks']} "
            f"H={summary['hetero_hidden_passed']}/{summary['n_tasks']} "
            f"(b={summary['paired_table']['b_rescues']}, c={summary['paired_table']['c_reversals']}, "
            f"FA={summary['oracle_diagnostics']['false_alarm_escalations']}/{summary['oracle_diagnostics']['escalated_count']})",
            flush=True,
        )

    ordered = [done_by_id[t.task_id] for t in tasks if t.task_id in done_by_id]
    final_summary = summarize_hetero_results(ordered)
    summary_json.write_text(json.dumps(final_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return final_summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="v0.4.0 Heterogeneous Cross-Model Oracle Verification CLI.")
    p.add_argument("--suite", choices=("cross_oracle12", "heldout50"), default="cross_oracle12")
    p.add_argument("--export-public-specs", type=Path, default=None, help="Write stripped public-only specs JSON.")
    p.add_argument("--eval-live", action="store_true", help="Run paired live heterogeneous oracle evaluation.")
    p.add_argument("--oracle-bundle", type=Path, default=None, help="Path to sanitized oracle bundle JSON.")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:18086")
    p.add_argument("--model", type=str, default="")
    p.add_argument("--api-key", type=str, default="")
    p.add_argument("--output-jsonl", type=Path, default=Path("outputs/cross_oracle12_hetero.jsonl"))
    p.add_argument("--summary-json", type=Path, default=Path("outputs/cross_oracle12_hetero_summary.json"))
    p.add_argument("--no-self-oracle-control", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-wait-slot", action="store_true")
    args = p.parse_args(argv)

    if args.export_public_specs is not None:
        tasks = _load_suite_tasks(args.suite)
        specs = export_public_only_specs(tasks)
        args.export_public_specs.parent.mkdir(parents=True, exist_ok=True)
        args.export_public_specs.write_text(json.dumps(specs, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(f"Exported {len(specs)} public-only specs to {args.export_public_specs}")
        return 0

    if args.eval_live:
        if not args.model or args.oracle_bundle is None:
            p.error("--model and --oracle-bundle are required with --eval-live")
        api_key = args.api_key or os.environ.get("STRATA_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        summary = run_hetero_paired_live(
            suite=args.suite,
            oracle_bundle_path=args.oracle_bundle,
            base_url=args.base_url,
            model=args.model,
            api_key=api_key,
            output_jsonl=args.output_jsonl,
            summary_json=args.summary_json,
            also_measure_self_oracle_false_alarm=not args.no_self_oracle_control,
            resume=not args.no_resume,
            wait_slot=not args.no_wait_slot,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=True))
        return 0

    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
