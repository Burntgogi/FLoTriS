"""Strict automated integrity audit for the blind HeldOut50 benchmark suite."""

from __future__ import annotations

import ast
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fn_adapter.bench_heldout50 import (
    HARD16_IDS,
    compute_heldout50_manifest,
    exact_mcnemar_two_sided,
    load_heldout50_tasks,
    summarize_paired_results,
)
from fn_adapter.bench_realistic import HIDDEN, PUBLIC, RealisticTask, _run_real_pytest, _source


def _imports_core_module(src: str) -> list[str]:
    tree = ast.parse(src)
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "core" or alias.name.startswith("core."):
                    bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "core" or mod.startswith("core."):
                bad.append(mod)
    return bad


def test_heldout50_count_uniqueness_and_zero_hard16_overlap():
    tasks = load_heldout50_tasks()
    assert len(tasks) == 50
    ids = [t.task_id for t in tasks]
    assert len(set(ids)) == 50
    assert HARD16_IDS.isdisjoint(ids)
    for t in tasks:
        assert t.split == "heldout50"
        assert t.final_evaluation_excluded is False
        assert "docs/spec.md" in t.files
        assert PUBLIC in t.files
        assert t.public_test_count >= 1
        assert t.hidden_test_count >= 2
        assert _imports_core_module(t.files[PUBLIC]) == [], f"{t.task_id} public test imports core"
        assert _imports_core_module(t.hidden_test) == [], f"{t.task_id} hidden test imports core"


def _audit_single_task(task: RealisticTask) -> tuple[str, list[str], float]:
    errs: list[str] = []
    t0 = time.monotonic()

    # 1. Starter files MUST fail tests/test_public.py
    pr_start = _run_real_pytest(_source(task.files), {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
    if pr_start.exit_code == 0:
        errs.append(f"starter unexpectedly passed public tests ({pr_start.passed_count}/{pr_start.collected})")

    # 2. Reference edits MUST pass 100% of public tests with exact collected count
    ref_src = {**_source(task.files), **task.reference_edits}
    pr_pub = _run_real_pytest(ref_src, {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
    if pr_pub.exit_code != 0 or pr_pub.collected != task.public_test_count or pr_pub.passed_count != task.public_test_count:
        errs.append(
            f"ref public failed: rc={pr_pub.exit_code} passed={pr_pub.passed_count}/{pr_pub.collected} "
            f"(expected {task.public_test_count})\n{pr_pub.output[-600:]}"
        )

    # 3. Reference edits MUST pass 100% of hidden tests with exact collected count
    t_hid = time.monotonic()
    pr_hid = _run_real_pytest(ref_src, {HIDDEN: task.hidden_test}, timeout_s=20.0)
    hid_dt = time.monotonic() - t_hid
    if pr_hid.exit_code != 0 or pr_hid.collected != task.hidden_test_count or pr_hid.passed_count != task.hidden_test_count:
        errs.append(
            f"ref hidden failed: rc={pr_hid.exit_code} passed={pr_hid.passed_count}/{pr_hid.collected} "
            f"(expected {task.hidden_test_count})\n{pr_hid.output[-600:]}"
        )
    if hid_dt > 5.0:
        errs.append(f"ref hidden too slow: {hid_dt:.2f}s > 5.0s")

    return task.task_id, errs, time.monotonic() - t0


def test_heldout50_all_50_starters_fail_and_references_pass():
    tasks = load_heldout50_tasks()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for tid, errs, dt in pool.map(_audit_single_task, tasks):
            if errs:
                failures.append(f"[{tid} ({dt:.2f}s)] " + " | ".join(errs))
    assert not failures, "\n".join(failures)


def test_heldout50_manifest_and_mcnemar_math():
    m1 = compute_heldout50_manifest(frozen_solver_commit="testsha")
    m2 = compute_heldout50_manifest(frozen_solver_commit="testsha")
    assert m1["count"] == 50
    assert m1["hard16_overlap"] == 0
    assert m1["suite_sha256"] == m2["suite_sha256"]
    assert m1["item_ids_sha256"] == m2["item_ids_sha256"]

    assert exact_mcnemar_two_sided(0, 0) == 1.0
    assert abs(exact_mcnemar_two_sided(6, 0) - 2.0 / 64.0) < 1e-12
    assert exact_mcnemar_two_sided(6, 0) < 0.05
    assert abs(exact_mcnemar_two_sided(5, 0) - 2.0 / 32.0) < 1e-12
    assert exact_mcnemar_two_sided(5, 0) > 0.05

    s = summarize_paired_results(
        [
            {"task_id": "t1", "anchor_hidden_passed": False, "v13_hidden_passed": True, "escalated": True, "chosen": "Plan_B", "attempts": [{"strict_public_ok": False, "wall_s": 10.0}], "ledger": {"wall_s": 25.0, "gpu_s": 24.0}},
            {"task_id": "t2", "anchor_hidden_passed": True, "v13_hidden_passed": True, "escalated": False, "chosen": "A_anchor", "attempts": [{"strict_public_ok": True, "wall_s": 10.0}], "ledger": {"wall_s": 11.0, "gpu_s": 10.0}},
        ]
    )
    assert s["anchor_salvage_hidden_passed"] == 1
    assert s["v13_hidden_passed"] == 2
    assert s["paired_table"]["b_rescues_anchor_fail_v13_pass"] == 1
    assert s["paired_table"]["c_reversals_anchor_pass_v13_fail"] == 0
    assert s["net_gain_tasks"] == 1
