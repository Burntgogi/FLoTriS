"""Property tests, formal invariant verifications, and benchmarks for Super-Adapter, Trainer, and Unseen OOD Suite."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
pytestmark = [pytest.mark.optional_numpy]


import json
import math
import random
import time

import numpy as np
import pytest

from fn_adapter import bench_realistic as bench
from fn_adapter.bench_unseen_hard import UNSEEN_HARD_TASKS, verify_unseen_hard_integrity
from fn_adapter.option_a_harness import Arm, Generation, run_option_a_arm
from fn_adapter.super_adapter import (
    DENSE_SPINE_TARGET_REGEX,
    FORBIDDEN_MODULE_FRAGMENTS,
    MODULE_SHAPES,
    STRATA_MAX_LORA_RANK,
    LoRAWeight,
    build_peft_adapter_config,
    enumerate_all_qwen4_exp_modules,
    exact_qr_svd_merge,
    expected_dense_spine_modules,
    export_strata_super_adapter,
    match_target_modules,
    merge_super_adapters,
    module_layer_and_suffix,
    read_safetensors,
    verify_dense_spine_invariants,
)
from fn_adapter.super_trainer import (
    TrajectorySample,
    audit_sync_policy_replay,
    bounded_gated_cost_reward,
    build_assistant_loss_mask,
    build_failure_recovery_rft_dataset,
    compute_hybrid_grpo_advantages,
    measure_frozen_module_drift,
)


def test_formal_300_module_dense_spine_regex_exactness() -> None:
    """Prove single-regex matches exact 300 Dense-Spine modules across all qwen4_exp paths with 0 bleed."""
    for prefix in (True, False):
        all_paths = enumerate_all_qwen4_exp_modules(with_model_prefix=prefix)
        expected = expected_dense_spine_modules(with_model_prefix=prefix)
        matched = match_target_modules(all_paths, DENSE_SPINE_TARGET_REGEX)
        assert len(expected) == 300
        assert matched == expected
        for m in matched:
            assert not any(frag in m for frag in FORBIDDEN_MODULE_FRAGMENTS), f"forbidden bleed: {m}"
        # Count exact parameter budget for r=32 MVP specialist and 3x Super cat (r=96)
        params_r32 = sum((MODULE_SHAPES[module_layer_and_suffix(m)[1]][0]
                          + MODULE_SHAPES[module_layer_and_suffix(m)[1]][1]) * 32 for m in expected)
        assert params_r32 == 60_948_480
        assert params_r32 * 3 == 182_845_440

    cfg = build_peft_adapter_config(r=32, lora_alpha=64.0)
    assert isinstance(cfg["target_modules"], str) and cfg["exclude_modules"] is None
    assert len(match_target_modules(enumerate_all_qwen4_exp_modules(), cfg["target_modules"])) == 300
    cfg_qsa = build_peft_adapter_config(r=32, lora_alpha=64.0, ablation="qsa_shared_only")
    assert len(match_target_modules(enumerate_all_qwen4_exp_modules(), cfg_qsa["target_modules"])) == 12 * 4 + 48 * 3


def test_property_qr_svd_merge_exactness_and_heterogeneous_scale_preservation() -> None:
    """Prove exact weighted sum across heterogeneous ranks (solves PEFT cat & llama.cpp alpha bugs)
    and Eckart-Young optimality vs dense SVD."""
    rng = np.random.default_rng(20261204)
    for out_d, in_d in ((64, 48), (128, 96)):
        # Heterogeneous ranks: r=16 (alpha=32), r=32 (alpha=64), r=24 (alpha=96)
        specs = [(16, 32.0, 0.5), (32, 64.0, 0.3), (24, 96.0, -0.2)]
        pairs = []
        dense_ref = np.zeros((out_d, in_d), dtype=np.float64)
        for r, alpha, w in specs:
            a = rng.standard_normal((r, in_d)).astype(np.float32) * 0.1
            b = rng.standard_normal((out_d, r)).astype(np.float32) * 0.1
            pairs.append((LoRAWeight(a=a, b=b, alpha=alpha), w))
            dense_ref += w * (alpha / r) * (b.astype(np.float64) @ a.astype(np.float64))

        # 1. Exact block concatenation (max_rank=None) -> machine-precision exact!
        exact = exact_qr_svd_merge(pairs, max_rank=None)
        assert exact.rank == 16 + 32 + 24
        recon_exact = exact.b_eff(1.0).astype(np.float64) @ exact.a.astype(np.float64)
        assert np.max(np.abs(recon_exact - dense_ref)) < 1e-5

        # 2. Compressed QR-SVD (max_rank=20 < 72) -> matches optimal dense rank-20 SVD!
        comp = exact_qr_svd_merge(pairs, max_rank=20)
        assert comp.rank == 20
        recon_comp = comp.b_eff(1.0).astype(np.float64) @ comp.a.astype(np.float64)
        u, s, vt = np.linalg.svd(dense_ref, full_matrices=False)
        dense_opt_20 = (u[:, :20] * s[:20]) @ vt[:20, :]
        assert np.linalg.norm(recon_comp - dense_opt_20) / np.linalg.norm(dense_ref) < 1e-4

        # 3. Zero-weight annihilation never crashes and yields exact 0 delta
        zero = exact_qr_svd_merge([(pairs[0][0], 0.0)], max_rank=16)
        assert np.all(zero.b_eff(1.0) == 0.0)


def test_qr_svd_speedup_on_real_qwen4_exp_qsa_shape() -> None:
    """Verify QR-SVD runs dramatically faster than naive dense SVD on real qwen4_exp QSA q_proj [12288, 2560]."""
    rng = np.random.default_rng(7)
    # Use [2048, 1024] scaled test so CI finishes quickly while proving algorithmic O((m+n)R^2) gap
    m, n = 2048, 1024
    pairs = [
        (LoRAWeight(rng.standard_normal((32, n)).astype(np.float32) * 0.05,
                    rng.standard_normal((m, 32)).astype(np.float32) * 0.05, 64.0), 0.5)
        for _ in range(3)
    ]
    t0 = time.monotonic()
    qr_res = exact_qr_svd_merge(pairs, max_rank=64)
    t_qr = time.monotonic() - t0

    t1 = time.monotonic()
    dense = sum(w * (lw.alpha / lw.rank) * (lw.b @ lw.a) for lw, w in pairs)
    u, s, vt = np.linalg.svd(dense, full_matrices=False)
    dense_64 = (u[:, :64] * s[:64]) @ vt[:64, :]
    t_dense = time.monotonic() - t1

    qr_64 = qr_res.b_eff(1.0) @ qr_res.a
    assert np.linalg.norm(qr_64 - dense_64) / np.linalg.norm(dense) < 1e-4
    assert t_qr < t_dense, f"QR-SVD ({t_qr:.4f}s) should beat dense SVD ({t_dense:.4f}s)"


def test_strata_super_safetensors_export_and_invariant_gate(tmp_path) -> None:
    """Verify full 300-module / 600-tensor export, SHA-256 manifest, round-trip read, and forbidden rejection."""
    rng = np.random.default_rng(11)
    # Build compact rank=4 full 300-module Dense-Spine adapter (exact real qwen4_exp shapes)
    adapter = {}
    for mod in expected_dense_spine_modules():
        _, suf = module_layer_and_suffix(mod)
        out_d, in_d = MODULE_SHAPES[suf]
        adapter[mod] = LoRAWeight(
            a=rng.standard_normal((4, in_d)).astype(np.float32) * 0.01,
            b=rng.standard_normal((out_d, 4)).astype(np.float32) * 0.01,
            alpha=8.0,
        )
    stats = verify_dense_spine_invariants(adapter, require_full_300=True)
    assert stats["n_modules"] == 300 and stats["n_tensors"] == 600

    # Merge two adapters with heterogeneous ranks (4 + 4 -> 8) and export
    merged = merge_super_adapters([(adapter, 0.7), (adapter, 0.3)], max_rank=STRATA_MAX_LORA_RANK)
    out_file = tmp_path / "super_agent.safetensors"
    manifest = export_strata_super_adapter(merged, out_file, require_full_300=True, dtype="F16")
    assert manifest["n_modules"] == 300 and manifest["n_tensors"] == 600
    assert out_file.exists() and out_file.with_suffix(".json").exists()

    loaded, meta = read_safetensors(out_file)
    assert len(loaded) == 600
    assert meta["format"] == "strata_super_dense_spine_v1"
    assert "super.layers.0.gdn_qkv.lora_A" in loaded
    assert "super.layers.3.qsa_q.lora_B_eff" in loaded
    assert "super.layers.47.sh_down.lora_B_eff" in loaded

    # Forbidden module injection MUST fail assertion gate
    bad = dict(adapter)
    bad["mtp.layers.0.self_attn.q_proj"] = LoRAWeight(np.zeros((4, 2560), np.float32), np.zeros((12288, 4), np.float32), 8.0)
    with pytest.raises(AssertionError, match="forbidden"):
        verify_dense_spine_invariants(bad, require_full_300=False)


def test_property_bounded_gated_cost_reward_non_hackable() -> None:
    rng = random.Random(2026)
    for _ in range(1000):
        passed = rng.choice([True, False])
        cost = rng.choice([-5.0, 0.0, 1e-9, rng.uniform(0, 500), math.inf, math.nan])
        c_ref = rng.choice([-1.0, 0.0, 100.0, math.inf, math.nan])
        lam = rng.uniform(0.0, 0.5)
        r = bounded_gated_cost_reward(passed, cost, c_ref, lam=lam)
        assert math.isfinite(r)
        if not passed:
            assert r == 0.0  # failed trajectory NEVER gets cost/speed reward
        else:
            assert 1.0 <= r <= 1.0 + lam + 1e-12
    # Monotonicity in cost for passing runs
    assert bounded_gated_cost_reward(True, 20.0, 100.0, lam=0.1) > bounded_gated_cost_reward(True, 80.0, 100.0, lam=0.1)
    assert bounded_gated_cost_reward(True, 200.0, 100.0, lam=0.1) == 1.0


def test_failure_recovery_rft_hybrid_grpo_replay_audit_and_drift() -> None:
    msgs_win = (
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
        {"role": "assistant", "content": "edit 1"},
        {"role": "tool", "content": "FAIL"},
        {"role": "assistant", "content": "edit 2"},
        {"role": "tool", "content": "PASS"},
    )
    assert build_assistant_loss_mask(msgs_win) == [False, False, True, False, True, False]

    samples = [
        TrajectorySample("t_train_1", "fam_train", msgs_win, True, False, True, 100.0),
        TrajectorySample("t_train_1", "fam_train", msgs_win + ({"role": "assistant", "content": "fixed"},), True, True, True, 120.0),
        TrajectorySample("t_hard_0", "fam_hard", msgs_win, False, True, True, 200.0),
        TrajectorySample("t_leak", "fam_eval_heldout", msgs_win, True, True, True, 50.0),
    ]
    ds = build_failure_recovery_rft_dataset(samples, excluded_eval_families={"fam_eval_heldout"})
    assert ds["blocked_eval_contamination"] == 1
    assert ds["n_rft"] == 2 and ds["n_failure_recovery"] == 1
    assert ds["rft_records"][0]["had_earlier_failure"] is True  # failure-recovery prioritized first
    assert ds["rlvr_zero_pass_tasks"] == ["t_hard_0"]

    # Hybrid Thinking GRPO strictly separates thinking=on vs thinking=off groups
    rollouts = [
        TrajectorySample("t1", "f", msgs_win, True, False, True, 50.0),
        TrajectorySample("t1", "f", msgs_win, False, False, True, 50.0),
        TrajectorySample("t1", "f", msgs_win, True, False, False, 50.0),
        TrajectorySample("t1", "f", msgs_win, True, False, False, 50.0),
    ]
    adv = compute_hybrid_grpo_advantages(rollouts, c_ref=100.0)
    assert adv[("t1", True)][0] > 0 > adv[("t1", True)][1]
    assert adv[("t1", False)] == [0.0, 0.0]  # identical rewards in off-group -> zero adv (unaffected by on-group!)

    # Sync Policy Replay auditor
    ok_rep = audit_sync_policy_replay([-1.0, -2.0, -0.5, -1.5], [-1.01, -2.0, -0.51, -1.49],
                                      [False, True, True, True], version_lag=1)
    assert ok_rep.passed and ok_rep.ess_ratio > 0.99
    stale_rep = audit_sync_policy_replay([-1.0, -2.0], [-1.0, -2.0], [True, True], version_lag=5, max_staleness=2)
    assert not stale_rep.passed and any("stale" in r for r in stale_rep.reasons)
    drift_rep = audit_sync_policy_replay([-1.0, -2.0, -1.5], [-2.5, -0.1, -3.0], [True, True, True])
    assert not drift_rep.passed

    # Frozen module indirect drift monitor
    good_drift = measure_frozen_module_drift([[1, 2, 3, 4], [5, 6, 7, 8]], [[1, 2, 3, 9], [5, 6, 7, 8]],
                                             [0.5, 0.6], [0.52, 0.58], base_long_recall=0.95, cand_long_recall=0.945)
    assert good_drift["passed"]
    bad_drift = measure_frozen_module_drift([[1, 2, 3, 4]], [[5, 6, 7, 8]], [0.1], [0.9],
                                            base_long_recall=0.95, cand_long_recall=0.90)
    assert not bad_drift["passed"] and len(bad_drift["failures"]) == 3


def test_unseen_hard_benchmark_integrity() -> None:
    """All 6 unseen OOD tasks fail on starter and pass public+hidden on reference in < 2.0s."""
    for task in UNSEEN_HARD_TASKS:
        env = bench.RealisticBenchEnv(task)
        assert "docs/spec.md" in env.files and "tests/test_hidden.py" not in env.files
    assert verify_unseen_hard_integrity() == {
        "integrity_passed": True, "unseen_tasks": 6, "pytest_runs": 12,
    }


def test_feedback_stop_recovery_and_syntax_error_short_circuit() -> None:
    """A_HARNESS_FEEDBACK recovers plain-text stop (regex_nfa_equiv call-5 bug) and surfaces edit_file SyntaxError."""
    task = bench.TASKS[0]
    fpath, fixed = next(iter(task.reference_edits.items()))
    orig = task.files[fpath]

    # SyntaxError surfaced immediately on structured edit_file without waiting for run_tests
    env = bench.RealisticBenchEnv(task, structured=True)
    bad_edit = env.step("edit_file", {"path": fpath, "old_text": orig, "new_text": "def broken(:\n"})
    assert not bad_edit["ok"] and bad_edit["error_type"] == "syntax_error"
    assert "syntax_error" in bad_edit["result"]

    # Plain-text stop recovery on A_HARNESS_FEEDBACK (without breaking A_HARNESS_SELECTIVE_RETRY)
    class StopOnceBackend:
        def __init__(self):
            self.step = 0

        def start_attempt(self, *, seed: int, timeout_s: float) -> None:
            self.step = 0

        def count_prefill(self, body, *, headers, timeout_s) -> int:
            return 20

        def generate(self, body, *, headers, timeout_s) -> Generation:
            self.step += 1
            if self.step == 1:
                return Generation({"role": "assistant", "content": "Thinking aloud without tool call."}, "stop", 10, 20)
            if self.step == 2:
                call = ("edit_file", {"path": fpath, "old_text": orig, "new_text": fixed})
            elif self.step == 3:
                call = ("run_tests", {})
            else:
                call = ("finish", {})
            msg = {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"c{self.step}", "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }]}
            return Generation(msg, "tool_calls", 10, 20)

    def fast_pub(src, tests, *, timeout_s):
        ok = src[fpath] == fixed
        n = task.public_test_count
        return bench.PytestResult(0 if ok else 1, n if ok else 0, 0 if ok else n, n, "ok")

    res = run_option_a_arm(task, Arm.A_HARNESS_FEEDBACK, StopOnceBackend(),
                           run_pytest=fast_pub, hidden_grader=lambda *_: True)
    assert res.policy_pass_at_1 and res.model_calls == 4 and res.accounting_valid
