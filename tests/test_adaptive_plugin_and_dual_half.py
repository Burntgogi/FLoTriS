"""Property & invariant tests for Adaptive Plugin, Dual-Half Super Trainer, Contrastive Margin, and CAA Steering."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
pytest.importorskip("torch", reason="optional dependency `torch` not installed (pip install 'flotris[train]')")
pytestmark = [pytest.mark.optional_numpy, pytest.mark.optional_torch]


import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fn_adapter.adaptive_plugin import (
    check_python_static_invariants,
    compute_caa_steering_vector,
    last_turn_had_error,
    select_adaptive_controls,
)
from fn_adapter.bench_hard_eval import HARD_AGENT_TASKS
from fn_adapter.bench_realistic import TASKS as REALISTIC_TASKS, RealisticBenchEnv
from fn_adapter.bench_unseen_hard import UNSEEN_HARD_TASKS
from fn_adapter.real_iq3s_trainer import (
    ExactIQ3SSuperSharedExpertTrainer,
    chunked_vocab_contrastive_margin_loss,
)
from fn_adapter.train_coding_suite import TRAIN_CODING_TASKS
from fn_adapter.train_iq3s_super_e2e import extract_failure_neg_indices, load_compact_tap, save_compact_tap


def test_ast_static_invariants_zero_false_positives_across_all_70_tasks() -> None:
    """Formal empirical invariant: 0 false positives across ALL 70 task workspaces & reference patches."""
    all_tasks = list(REALISTIC_TASKS) + list(HARD_AGENT_TASKS) + list(UNSEEN_HARD_TASKS) + list(TRAIN_CODING_TASKS)
    assert len(all_tasks) == 70
    checked_files = 0
    for task in all_tasks:
        for rel, content in task.files.items():
            if rel.endswith(".py"):
                res = check_python_static_invariants(content, filename=f"{task.task_id}:{rel}")
                assert res["syntax_error"] is None, f"init syntax err on {task.task_id}:{rel}: {res}"
                assert res["warnings"] == [], f"false positive on init {task.task_id}:{rel}: {res['warnings']}"
                checked_files += 1
        for rel, content in task.reference_edits.items():
            if rel.endswith(".py"):
                res = check_python_static_invariants(content, filename=f"{task.task_id}:ref:{rel}")
                assert res["syntax_error"] is None, f"ref syntax err on {task.task_id}:{rel}: {res}"
                assert res["warnings"] == [], f"false positive on ref {task.task_id}:{rel}: {res['warnings']}"
                checked_files += 1
    assert checked_files >= 200


def test_ast_static_invariants_catches_real_bugs_and_env_is_clean_otherwise() -> None:
    # 1. Syntax error
    r1 = check_python_static_invariants("def broken(:\n    pass\n")
    assert r1["syntax_error"] is not None

    # 2. Duplicate method/function definition
    r2 = check_python_static_invariants("def foo(x):\n    return x\n\ndef foo(x):\n    return x + 1\n")
    assert any("duplicate definition `foo`" in w for w in r2["warnings"])

    # 3. Unconditional self-recursion
    r3 = check_python_static_invariants("def spin(n):\n    return spin(n - 1)\n")
    assert any("unconditional direct self-recursion" in w for w in r3["warnings"])

    # 4. Undefined global typo
    r4 = check_python_static_invariants("def calc(x):\n    return x + nonexistent_helper_xyz\n")
    assert any("possibly undefined name `nonexistent_helper_xyz`" in w for w in r4["warnings"])

    # 5. Integration in RealisticBenchEnv.edit_file: clean edit has NO `static_warnings` key; buggy edit reports it
    task = HARD_AGENT_TASKS[0]
    env = RealisticBenchEnv(task, structured=True)
    target_path = next(p for p in task.reference_edits if p.endswith(".py"))
    clean_out = env.step(
        "edit_file",
        {"path": target_path, "old_text": task.files[target_path], "new_text": task.reference_edits[target_path]},
    )
    assert clean_out["ok"] is True
    assert "static_warnings" not in clean_out["result"]

    buggy_src = task.reference_edits[target_path] + "\ndef _bad_spin(x):\n    return _bad_spin(x)\n"
    buggy_out = env.step(
        "edit_file",
        {"path": target_path, "old_text": task.reference_edits[target_path], "new_text": buggy_src},
    )
    assert buggy_out["ok"] is True
    assert "static_warnings" in buggy_out["result"]
    assert any("self-recursion" in w for w in buggy_out["result"]["static_warnings"])


def test_adaptive_error_triggered_compute_invariants() -> None:
    dummy_tools = [{"type": "function", "function": {"name": "run_tests"}}]

    # 1. Non-tool fast path MUST ALWAYS keep T=1, super_scale=0.0, cd=0.0 even if text mentions errors
    ctrl_direct = select_adaptive_controls(
        [{"role": "user", "content": "Explain AssertionError and Traceback in Python."}],
        None,
        base_agent_passes=2,
        error_boost_passes=3,
        agent_super_scale=1.0,
        error_cd_omega=0.15,
    )
    assert ctrl_direct.loop_passes == 1
    assert ctrl_direct.super_scale == 0.0
    assert ctrl_direct.loop_cd_omega == 0.0
    assert ctrl_direct.reason == "non_tool_fast_path"

    # 2. Clean agent turn -> standard T=2, cd=0.0
    msgs_clean = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": True, "result": {"content": "x = 1"}})},
    ]
    assert not last_turn_had_error(msgs_clean)
    ctrl_clean = select_adaptive_controls(
        msgs_clean, dummy_tools, base_agent_passes=2, error_boost_passes=3, agent_super_scale=0.5, error_cd_omega=0.1
    )
    assert ctrl_clean.loop_passes == 2
    assert ctrl_clean.super_scale == 0.5
    assert ctrl_clean.loop_cd_omega == 0.0
    assert ctrl_clean.reason == "agent_standard"

    # 3. Failed test / traceback / timeout / harness_feedback -> boosts to T=3 + error_super_scale + error_cd_omega
    for err_msg in [
        {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"ok": True, "result": {"passed": False, "exit_code": 1}})},
        {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"ok": False, "error": "edit_mismatch"})},
        {"role": "tool", "tool_call_id": "c2", "content": "pytest timed out after 30.0s"},
        {"role": "user", "content": '{"harness_feedback": {"public_tests_passed": false}}'},
    ]:
        msgs_err = msgs_clean + [{"role": "assistant", "content": ""}, err_msg]
        assert last_turn_had_error(msgs_err)
        ctrl_err = select_adaptive_controls(
            msgs_err, dummy_tools, base_agent_passes=2, error_boost_passes=3,
            agent_super_scale=0.0, error_super_scale=0.5, error_cd_omega=0.12
        )
        assert ctrl_err.loop_passes == 3
        assert ctrl_err.super_scale == 0.5
        assert ctrl_err.loop_cd_omega == 0.12
        assert ctrl_err.reason == "error_recovery_boost"

    # 4. Subsequent clean turn resets back to T=2
    msgs_recovered = msgs_clean + [
        {"role": "assistant", "content": ""},
        {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"ok": False, "error": "edit_mismatch"})},
        {"role": "assistant", "content": ""},
        {"role": "tool", "tool_call_id": "c3", "content": json.dumps({"ok": True, "result": {"passed": True, "exit_code": 0}})},
    ]
    assert not last_turn_had_error(msgs_recovered)

    # 5. Selective-retry attempt 2 escalates to retry_super_scale without affecting attempt 1
    msgs_retry = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "prompt"},
        {"role": "user", "content": '{"retry": {"checkout": "original", "public_summary": "failed"}}'},
    ]
    ctrl_retry = select_adaptive_controls(
        msgs_retry, dummy_tools, base_agent_passes=2, agent_super_scale=0.0,
        retry_super_scale=1.0, retry_loop_passes=2,
    )
    assert ctrl_retry.loop_passes == 2
    assert ctrl_retry.super_scale == 1.0
    assert ctrl_retry.reason == "retry_super_escalation"


def test_dual_half_trainer_zero_init_identity_grad_and_strata_export(tmp_path: Path) -> None:
    torch.manual_seed(0)
    T = 6
    hc, n_embd, k_ff, k_qw, hc_lr = 4, 2560, 640, 6144, 64
    layers = list(range(40, 48))

    model = ExactIQ3SSuperSharedExpertTrainer(
        full_layers=[47],
        down_only_layers=list(range(40, 47)),
        attn_out_layers=layers,
        base_down_weights={47: torch.randn(n_embd, k_ff) * 0.02},
        output_hc_norm=torch.ones(hc * n_embd),
        output_hc_down=torch.randn(hc_lr, hc * n_embd) * 0.02,
        output_hc_up=torch.randn(hc * n_embd, hc_lr) * 0.02,
        rank=8,
        alpha=16.0,
        attn_rank=8,
        attn_alpha=16.0,
    )
    # 3 (L47 full) + 7 (L40..46 down) + 8 (L40..47 attn out) = 18 modules
    assert len(model.module_names) == 18

    R_base = torch.randn(T, hc * n_embd)
    taps = {}
    for l in layers:
        td = {
            "sgate_base": torch.randn(T, k_ff),
            "sup_base": torch.randn(T, k_ff),
            "sg": torch.randn(T),
            "inj": torch.randn(T, hc),
            "attn_h": torch.randn(T, k_qw).half(),
            "attn_inj": torch.randn(T, hc),
        }
        if l == 47:
            td["x_ffn"] = torch.randn(T, n_embd)
        taps[l] = td

    # Zero-init exact identity invariant
    h_cand, h_base = model.forward_from_tap(R_base, taps)
    assert torch.allclose(h_cand, h_base, atol=1e-6)

    # All 18 lora_b modules receive finite non-zero gradients
    loss = (h_cand ** 2).mean()
    loss.backward()
    for name, mod in model.lora_modules.items():
        assert mod.lora_b.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(mod.lora_b.grad).all()
        assert float(mod.lora_b.grad.abs().sum()) > 0.0, f"zero grad on {name}"

    # Export safetensors and verify Strata key naming (gdn_out for 40..42,44..46; qsa_o for 43,47)
    out_sf = tmp_path / "dual_half_test.safetensors"
    meta = model.export_strata_safetensors(out_sf, dtype="F32", profile="agent")
    assert meta["n_modules"] == 18
    raw = out_sf.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    for l in (40, 41, 42, 44, 45, 46):
        assert f"super.layers.{l}.gdn_out.lora_A" in hdr
        assert f"super.layers.{l}.gdn_out.lora_B_eff" in hdr
    for l in (43, 47):
        assert f"super.layers.{l}.qsa_o.lora_A" in hdr
        assert f"super.layers.{l}.qsa_o.lora_B_eff" in hdr
    assert "super.layers.47.sh_gate.lora_A" in hdr
    assert "super.layers.40.sh_down.lora_B_eff" in hdr


def test_contrastive_margin_loss_matches_dense_and_is_bounded() -> None:
    torch.manual_seed(7)
    T, D, V = 12, 32, 100
    h_c = torch.randn(T, D, requires_grad=True)
    h_r = torch.randn(T, D)
    lm_w = torch.randn(V, D) * 0.1
    neg_ids = torch.randint(0, V, (T,))

    loss_chunked, st = chunked_vocab_contrastive_margin_loss(
        h_c, h_r, neg_ids, lm_w, margin=0.08, kl_weight=0.25, chunk_size=29
    )

    # Exact dense reference
    lc = h_c @ lm_w.T
    lr = h_r @ lm_w.T
    log_pc = F.log_softmax(lc, dim=-1)
    log_pr = F.log_softmax(lr, dim=-1)
    ar = torch.arange(T)
    neg_hinge_ref = F.relu((log_pc[ar, neg_ids] - log_pr[ar, neg_ids]) + 0.08).mean()
    kl_ref = (log_pc.exp() * (log_pc - log_pr)).sum(dim=-1).mean()
    loss_ref = neg_hinge_ref + 0.25 * kl_ref

    assert abs(float(loss_chunked.item()) - float(loss_ref.item())) < 1e-5
    assert abs(st["neg_hinge"] - float(neg_hinge_ref.item())) < 1e-5
    assert abs(st["kl_loss"] - float(kl_ref.item())) < 1e-5

    # Boundedness check: if candidate already suppressed neg_ids well below ref, hinge == 0.0
    with torch.no_grad():
        lm_w2 = torch.eye(D)
        h_r2 = torch.zeros(4, D)
        h_c2 = torch.zeros(4, D)
        ids2 = torch.tensor([0, 1, 2, 3])
        h_c2[torch.arange(4), ids2] = -5.0
        _, st2 = chunked_vocab_contrastive_margin_loss(h_c2, h_r2, ids2, lm_w2, margin=0.08, kl_weight=0.0, chunk_size=7)
        assert st2["neg_hinge"] == 0.0


def test_failure_neg_mask_isolates_error_and_late_turns_only() -> None:
    # 4 assistant turns: turn 0 (clean read), turn 1 (clean edit), turn 2 (after error), turn 3 (final fail)
    messages = [
        {"role": "user", "content": "solve"},
        {"role": "assistant", "content": "turn0"},
        {"role": "tool", "content": json.dumps({"ok": True, "result": {"files": ["a.py"]}})},
        {"role": "assistant", "content": "turn1"},
        {"role": "tool", "content": json.dumps({"ok": False, "error": "edit_mismatch"})},
        {"role": "assistant", "content": "turn2"},
        {"role": "tool", "content": json.dumps({"ok": True, "result": {"passed": False, "exit_code": 1}})},
        {"role": "assistant", "content": "turn3"},
    ]
    # 4 spans: [10..15), [20..25), [30..35), [40..45)
    mask = [False] * 50
    for s in (10, 20, 30, 40):
        for i in range(s, s + 5):
            mask[i] = True
    neg_idx = extract_failure_neg_indices(mask, messages, n_pred=50)
    neg_set = set(neg_idx.tolist())
    # Early clean turns 0 and 1 MUST NOT be penalized!
    assert neg_set.isdisjoint(range(10, 15))
    assert neg_set.isdisjoint(range(20, 25))
    # Error-triggered turn 2 and final turn 3 MUST be included!
    assert set(range(30, 35)).issubset(neg_set)
    assert set(range(40, 45)).issubset(neg_set)


def test_caa_steering_vector_separates_win_and_fail() -> None:
    rng = np.random.default_rng(123)
    win = rng.normal(loc=1.0, scale=0.3, size=(20, 64)).astype(np.float32)
    fail = rng.normal(loc=-1.0, scale=0.3, size=(15, 64)).astype(np.float32)
    caa = compute_caa_steering_vector(win, fail)
    assert abs(float(np.linalg.norm(caa["vector"])) - 1.0) < 1e-5
    assert caa["mean_win_proj"] > caa["mean_fail_proj"]
    assert caa["cohen_d"] > 5.0


def test_compact_tap_slices_and_cleans_raw_files(tmp_path: Path) -> None:
    tap_dir = tmp_path / "tap0"
    tap_dir.mkdir()
    (tap_dir / "R_post_47.f32").write_bytes(b"0" * 16)
    (tap_dir / "L47_attn_h.f16").write_bytes(b"0" * 16)
    T = 10
    rec = {
        "n_tokens": T,
        "R_post_47": np.arange(T * 8, dtype=np.float32).reshape(T, 8),
        "layers": {
            47: {
                "sgate_base": np.ones((T, 4), dtype=np.float32),
                "sup_base": np.ones((T, 4), dtype=np.float32) * 2,
                "sg": np.linspace(0, 1, T, dtype=np.float32),
                "inj": np.ones((T, 4), dtype=np.float32),
                "x_ffn": np.ones((T, 8), dtype=np.float32),
                "attn_h": np.ones((T, 12), dtype=np.float16),
                "attn_inj": np.ones((T, 4), dtype=np.float32),
            }
        },
    }
    targets = np.arange(100, 100 + T, dtype=np.int64)
    sel = np.array([2, 5, 8], dtype=np.int64)
    out = save_compact_tap(tap_dir, rec, sel, targets)
    assert out.exists()
    assert not (tap_dir / "R_post_47.f32").exists()
    assert not (tap_dir / "L47_attn_h.f16").exists()
    loaded = load_compact_tap(tap_dir, [47])
    assert loaded["n_tokens"] == 3
    assert loaded["targets"].tolist() == [102, 105, 108]
    assert np.allclose(loaded["R_post_47"], rec["R_post_47"][sel])
    assert loaded["layers"][47]["attn_h"].dtype == np.float16
    assert loaded["layers"][47]["attn_h"].shape == (3, 12)

