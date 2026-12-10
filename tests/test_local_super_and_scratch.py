"""Tests for Steps 2-5: Scratch run_python self-test, RFT JSONL collector, Local 3090x2/3070Ti trainer, and MTP co-calibration."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
pytest.importorskip("torch", reason="optional dependency `torch` not installed (pip install 'flotris[train]')")
pytestmark = [pytest.mark.optional_numpy, pytest.mark.optional_torch]


import json

import pytest
import torch
import torch.nn as nn

from fn_adapter import bench_realistic as bench
from fn_adapter.local_super_trainer import (
    DenseSpineLoRALinear,
    LastKSuperBlock,
    chunked_vocab_ce_kl_loss,
    co_calibrate_mtp_step,
    curate_rft_jsonl,
    default_local_plans,
    expected_mtp_acceptance,
)
from fn_adapter.option_a_harness import Arm, Generation, run_option_a_arm
from fn_adapter.super_adapter import read_safetensors


def test_local_hardware_plans_fit_3090x2_and_3070ti_3070() -> None:
    plans = {p.name: p for p in default_local_plans()}
    p4 = plans["hikari_2x3090_last4L_bf16"]
    p8 = plans["hikari_2x3090_last8L_int8"]
    p1 = plans["dual8g_3070ti_3070_last1L_int8"]
    assert p4.fits_vram and p4.n_trainable_layers == 4 and p4.n_lora_modules == 25 and p4.est_peak_vram_gib < 30.0
    assert p8.fits_vram and p8.n_trainable_layers == 8 and p8.n_lora_modules == 50 and p8.est_peak_vram_gib < 32.0
    assert p1.fits_vram and p1.n_trainable_layers == 1 and p1.n_lora_modules == 7 and p1.est_peak_vram_gib < 8.0


def test_chunked_vocab_ce_kl_matches_dense_forward_and_backward() -> None:
    torch.manual_seed(42)
    b, d, v = 6, 32, 137
    h_c = torch.randn(b, d, requires_grad=True)
    h_r = torch.randn(b, d)
    w = torch.randn(v, d) * 0.2
    targets = torch.randint(0, v, (b,))
    mask = torch.tensor([False, True, True, False, True, True])

    # Dense reference on masked rows
    h_c_ref = h_c.detach().clone().requires_grad_(True)
    lc = h_c_ref[mask] @ w.T
    lr = h_r[mask] @ w.T
    log_pc = torch.log_softmax(lc, dim=-1)
    log_pr = torch.log_softmax(lr, dim=-1)
    ce_ref = torch.nn.functional.nll_loss(log_pc, targets[mask])
    kl_ref = (log_pc.exp() * (log_pc - log_pr)).sum(dim=-1).mean()
    loss_ref = ce_ref + 0.15 * kl_ref
    loss_ref.backward()

    loss_act, m = chunked_vocab_ce_kl_loss(h_c, h_r, targets, w, mask=mask, kl_weight=0.15, chunk_size=19)
    loss_act.backward()

    assert abs(loss_act.item() - loss_ref.item()) < 1e-5
    assert abs(m["ce_loss"] - ce_ref.item()) < 1e-5
    assert abs(m["kl_loss"] - kl_ref.item()) < 1e-5
    assert m["n_tokens"] == 4
    assert (h_c.grad - h_c_ref.grad).abs().max().item() < 1e-5


def test_lastk_super_block_zero_init_train_and_strata_export(tmp_path) -> None:
    torch.manual_seed(7)
    block = LastKSuperBlock(start_layer=47, rank=4, alpha=8.0)
    assert len(block.module_names) == 7  # Layer 47 QSA (4) + Shared Expert (3)

    # Zero-init B -> delta == 0 on every projection at step 0
    for mod in block.lora_modules.values():
        assert isinstance(mod, DenseSpineLoRALinear)
        assert torch.all(mod.lora_b == 0.0)

    h_in = torch.randn(4, 2560) * 0.1
    with torch.no_grad():
        h_ref = block(h_in).clone()
    lm_head = torch.randn(64, 2560) * 0.05
    targets = torch.tensor([1, 5, 11, 23])

    opt = torch.optim.AdamW(block.parameters(), lr=5e-3)
    losses = []
    for _ in range(4):
        opt.zero_grad()
        h_out = block(h_in)
        loss, _ = chunked_vocab_ce_kl_loss(h_out, h_ref, targets, lm_head, kl_weight=0.05, chunk_size=16)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]

    out_sf = tmp_path / "layer47_super.safetensors"
    manifest = block.export_strata_safetensors(out_sf, dtype="F32")
    assert manifest["n_modules"] == 7 and manifest["n_tensors"] == 14
    loaded, meta = read_safetensors(out_sf)
    assert len(loaded) == 14 and meta["format"] == "strata_super_dense_spine_v1"
    assert "super.layers.47.qsa_q.lora_B_eff" in loaded
    assert "super.layers.47.sh_down.lora_A" in loaded


def test_mtp_co_calibration_improves_expected_acceptance() -> None:
    torch.manual_seed(13)
    b, d, v = 16, 32, 64
    h = torch.randn(b, d)
    target_proj = nn.Linear(d, v, bias=False)
    mtp_head = nn.Linear(d, v, bias=False)
    with torch.no_grad():
        target_logits = target_proj(h) * 2.0
        p_t = torch.softmax(target_logits, dim=-1)
        acc0 = expected_mtp_acceptance(p_t, torch.softmax(mtp_head(h), dim=-1))

    opt = torch.optim.AdamW(mtp_head.parameters(), lr=0.1)
    first_kl = None
    last_stat = None
    for _ in range(25):
        last_stat = co_calibrate_mtp_step(mtp_head, h, target_logits, opt)
        if first_kl is None:
            first_kl = last_stat["kl_loss"]
    assert last_stat is not None
    assert last_stat["kl_loss"] < first_kl * 0.25
    assert last_stat["acceptance_after"] > acc0 + 0.25


def test_scratch_python_tool_isolation_and_rft_trajectory_curation(tmp_path) -> None:
    task = bench.TASKS[0]
    fpath, fixed = next(iter(task.reference_edits.items()))
    orig = task.files[fpath]

    # Direct env check: run_python works read-only on src/, blocks hidden access, survives syntax/runtime errors
    env = bench.RealisticBenchEnv(task, structured=True, enable_scratch_python=True)
    ok_res = env.step("run_python", {"code": "import os; print(sorted(os.listdir('src')))"})
    assert ok_res["ok"] and "tests/test_hidden.py" not in ok_res["result"]["output"]
    # Attempt to mutate src/ inside run_python does NOT affect env.files
    mut_res = env.step("run_python", {"code": f"open({fpath!r}, 'w').write('HACKED')"})
    assert mut_res["ok"] and env.files[fpath] == orig

    # End-to-end harness with scratch tool + trajectory capture -> curate_rft_jsonl
    class ScratchBackend:
        def __init__(self):
            self.step = 0

        def start_attempt(self, *, seed: int, timeout_s: float) -> None:
            self.step = 0

        def count_prefill(self, body, *, headers, timeout_s) -> int:
            assert any(t["function"]["name"] == "run_python" for t in body["tools"])
            return 25

        def generate(self, body, *, headers, timeout_s) -> Generation:
            self.step += 1
            if self.step == 1:
                call = ("run_python", {"code": "assert False, 'caught edge case'"})
            elif self.step == 2:
                call = ("edit_file", {"path": fpath, "old_text": orig, "new_text": fixed})
            elif self.step == 3:
                call = ("run_python", {"code": "print('edge case ok')"})
            elif self.step == 4:
                call = ("run_tests", {})
            else:
                call = ("finish", {})
            msg = {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"c{self.step}", "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }]}
            return Generation(msg, "tool_calls", 12, 25)

    def fast_pub(src, tests, *, timeout_s):
        ok = src[fpath] == fixed
        n = task.public_test_count
        return bench.PytestResult(0 if ok else 1, n if ok else 0, 0 if ok else n, n, "ok")

    traj: dict = {}
    res = run_option_a_arm(task, Arm.A_HARNESS_FEEDBACK, ScratchBackend(),
                           run_pytest=fast_pub, hidden_grader=lambda *_: True,
                           enable_scratch_python=True, trajectory_out=traj)
    assert res.policy_pass_at_1 and traj["passed"] and traj["had_earlier_failure"]

    raw_jsonl = tmp_path / "raw.jsonl"
    raw_jsonl.write_text(json.dumps(traj) + "\n", encoding="utf-8")
    summary = curate_rft_jsonl(raw_jsonl, tmp_path / "curated.jsonl", excluded_eval_families={"other_eval"})
    assert summary["n_rft"] == 1 and summary["n_failure_recovery"] == 1 and summary["blocked_eval_contamination"] == 0
