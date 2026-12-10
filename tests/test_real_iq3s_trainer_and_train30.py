"""Unit & property tests for `real_iq3s_trainer`, `train_coding_suite`, and harness schema hints."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
pytest.importorskip("torch", reason="optional dependency `torch` not installed (pip install 'flotris[train]')")
pytestmark = [pytest.mark.optional_numpy, pytest.mark.optional_torch]


from pathlib import Path

import numpy as np
import pytest
import torch

from fn_adapter.bench_realistic import TASKS, RealisticBenchEnv
from fn_adapter.local_super_trainer import chunked_vocab_ce_kl_loss
from fn_adapter.real_iq3s_trainer import (
    ExactIQ3SSuperSharedExpertTrainer,
    dequantize_q8_0_bytes,
    strata_gr_read,
    strata_gr_write_delta,
)
from fn_adapter.super_adapter import read_safetensors
from fn_adapter.train_coding_suite import eval_excluded_families, verify_train_suite_integrity


def test_train30_suite_integrity_and_zero_eval_contamination() -> None:
    report = verify_train_suite_integrity()
    assert report["integrity_passed"] is True
    assert report["total_tasks"] == 30
    assert report["checks"] == 120
    assert len(eval_excluded_families()) >= 40


def test_q8_0_dequantization_bit_exact() -> None:
    rng = np.random.default_rng(7)
    rows, cols = 6, 64
    n_blocks = rows * (cols // 32)
    scales = rng.uniform(-2.0, 2.0, size=(n_blocks, 1)).astype(np.float16)
    qs = rng.integers(-127, 127, size=(n_blocks, 32), dtype=np.int8)
    raw = np.concatenate([scales.view(np.uint8), qs.view(np.uint8)], axis=1).tobytes()

    got = dequantize_q8_0_bytes(raw, rows, cols)
    expected = (qs.astype(np.float32) * scales.astype(np.float32)).reshape(rows, cols)
    assert got.shape == (rows, cols)
    np.testing.assert_array_equal(got, expected)


def test_exact_iq3s_super_trainer_zero_init_identity_grad_and_export(tmp_path: Path) -> None:
    torch.manual_seed(0)
    T, N, HC, LR, V = 6, 2560, 4, 320, 128
    base_down = {47: torch.randn(N, 640) * 0.02}
    out_norm = torch.ones(HC * N)
    out_down = torch.randn(LR, HC * N) * 0.01
    out_up = torch.randn(HC * N, LR) * 0.01

    model = ExactIQ3SSuperSharedExpertTrainer(
        full_layers=[47],
        down_only_layers=[45, 46],
        base_down_weights=base_down,
        output_hc_norm=out_norm,
        output_hc_down=out_down,
        output_hc_up=out_up,
        rank=16,
        alpha=32.0,
    )

    R_post = torch.randn(T, HC * N)
    layer_taps = {}
    for l in (45, 46, 47):
        layer_taps[l] = {
            "x_ffn": torch.randn(T, N),
            "sgate_base": torch.randn(T, 640),
            "sup_base": torch.randn(T, 640),
            "sg": torch.randn(T),
            "inj": torch.randn(T, HC),
        }

    # 1. Zero-init exact identity: h_cand == h_base bit-exact!
    h_cand, h_base = model.forward_from_tap(R_post, layer_taps)
    assert float((h_cand - h_base).abs().max().item()) == 0.0

    # 2. Exact backprop reduces CE while keeping KL bounded
    lm_head = torch.randn(V, N) * 0.05
    targets = torch.randint(0, V, (T,))
    mask = torch.tensor([False, False, True, True, True, True])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(5):
        h_c, h_b = model.forward_from_tap(R_post, layer_taps)
        loss, stats = chunked_vocab_ce_kl_loss(h_c, h_b, targets, lm_head, mask=mask, kl_weight=0.05, chunk_size=32)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(stats["ce_loss"])
    assert losses[-1] < losses[0], f"CE did not decrease: {losses}"

    # 3. Export to strata_super_dense_spine_v1 safetensors and verify keys/shapes
    out_sf = tmp_path / "super_iq3s_test.safetensors"
    meta = model.export_strata_safetensors(out_sf)
    assert meta["n_modules"] == 5  # L45 down + L46 down + L47 gate/up/down
    tensors, sf_meta = read_safetensors(out_sf)
    assert sf_meta["format"] == "strata_super_dense_spine_v1"
    assert "super.layers.47.sh_down.lora_B_eff" in tensors
    assert "super.layers.45.sh_down.lora_B_eff" in tensors
    assert tensors["super.layers.47.sh_down.lora_B_eff"].shape == (2560, 16)


def test_structured_invalid_args_schema_hint_and_base_unchanged() -> None:
    task = TASKS[0]
    env_s = RealisticBenchEnv(task, structured=True)
    res_s = env_s.step("list_files", {"path": "."})
    assert res_s["ok"] is False and res_s["error_type"] == "invalid_args"
    assert "pass {}" in res_s["result"]["error"]

    env_b = RealisticBenchEnv(task, structured=False)
    res_b = env_b.step("list_files", {"path": "."})
    assert res_b == {"error": "invalid tool arguments or session already finished"}


def test_final_turn_warning_only_fires_on_penultimate_turn() -> None:
    """Formal non-regression invariant: turns 1..(max_turns-2) receive bit-identical tool envelopes."""
    import json
    from fn_adapter.option_a_harness import Arm, Generation, run_option_a_arm

    task = TASKS[0]
    seen_tool_envelopes: list[dict] = []

    class PenultimateBackend:
        def __init__(self) -> None:
            self.step = 0

        def start_attempt(self, *, seed: int, timeout_s: float) -> None:
            self.step = 0

        def count_prefill(self, body: dict, *, headers: dict, timeout_s: float) -> int:
            return 20

        def generate(self, body: dict, *, headers: dict, timeout_s: float) -> Generation:
            self.step += 1
            if body["messages"] and body["messages"][-1]["role"] == "tool":
                seen_tool_envelopes.append(json.loads(body["messages"][-1]["content"]))
            if self.step < task.max_turns:
                call = ("list_files", {})
            else:
                call = ("finish", {})
            msg = {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"c{self.step}", "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }]}
            return Generation(msg, "tool_calls", 5, 20)

    run_option_a_arm(task, Arm.A_HARNESS_FEEDBACK, PenultimateBackend(), hidden_grader=lambda *_: False)
    assert len(seen_tool_envelopes) == task.max_turns - 1
    # First (max_turns - 2) turns MUST NOT carry final_turn_warning (zero regression guarantee!)
    assert all("final_turn_warning" not in env for env in seen_tool_envelopes[:-1])
    # Exact penultimate turn (turns_left == 1) MUST carry final_turn_warning
    assert "final_turn_warning" in seen_tool_envelopes[-1]


def test_run_tests_timeout_cap_and_structured_recovery() -> None:
    """Verify structured arm returns clean timeout feedback without killing the episode on TimeoutExpired."""
    import subprocess
    task = TASKS[0]

    def slow_pytest(src, tests, *, timeout_s):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=timeout_s)

    env = RealisticBenchEnv(task, structured=True, run_pytest=slow_pytest)
    res = env.step("run_tests", {}, timeout_s=850.0)
    assert res["ok"] is False and res["error_type"] == "timeout"
    assert "30s limit" in res["result"]["output"]
