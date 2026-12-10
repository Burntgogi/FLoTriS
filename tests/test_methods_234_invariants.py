"""Property & invariant tests for Method 2 (Native Strata CAA GGUF), Method 3 (Exact GRPO), and Method 4 (MTP Draft Vocab)."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
pytest.importorskip("torch", reason="optional dependency `torch` not installed (pip install 'flotris[train]')")
pytestmark = [pytest.mark.optional_numpy, pytest.mark.optional_torch]


import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fn_adapter.caa_cvec import (
    apply_strata_cvec_torch,
    compute_hc_shared_caa_directions,
    sweep_cvec_exact_l47,
    write_strata_cvec_gguf,
)
from fn_adapter.cross_verify_plugin import (
    CandidatePatch,
    extract_python_code_block,
    select_best_candidate_codet,
    select_by_cross_verification,
    split_pytest_functions,
)
from fn_adapter.grpo_exact_trainer import build_grpo_mixed_groups, chunked_vocab_grpo_loss
from fn_adapter.mtp_code_accel import build_coding_korean_draft_vocabs, read_draft_vocab, write_draft_vocab
from fn_adapter.real_iq3s_trainer import GGML_TYPE_F32, load_gguf_tensors, parse_gguf_tensor_index


def test_method2_cvec_gguf_roundtrip_and_orthogonal_projection_invariant(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    d47 = rng.normal(size=(2560,)).astype(np.float32)
    d47 /= np.linalg.norm(d47)
    gguf_path = tmp_path / "caa_L47.gguf"
    meta = write_strata_cvec_gguf({47: d47}, gguf_path)
    assert meta["layers"] == [47]
    assert meta["bytes"] > 2560 * 4

    # Parse back using our independent GGUF v3 reader -> exact bitwise match + required metadata!
    raw_bytes = gguf_path.read_bytes()
    assert b"general.architecture" in raw_bytes and b"controlvector" in raw_bytes
    assert b"controlvector.model_hint" in raw_bytes and b"qwen4exp" in raw_bytes
    _, info_map = parse_gguf_tensor_index(gguf_path)
    assert "direction.47" in info_map
    assert info_map["direction.47"].ggml_type == GGML_TYPE_F32
    assert info_map["direction.47"].dims == (2560,)
    loaded = load_gguf_tensors(gguf_path, ["direction.47"], dtype=torch.float32)["direction.47"].numpy()
    assert np.allclose(loaded, d47, atol=1e-7)

    # Zero-scale identity invariant & exact orthogonal ablation invariant (`project` scale=1.0 -> dot==0)
    R = torch.randn(5, 4 * 2560)
    v = torch.from_numpy(d47)
    assert torch.allclose(apply_strata_cvec_torch(R, v, scale=0.0, mode="add"), R, atol=1e-7)
    assert torch.allclose(apply_strata_cvec_torch(R, v, scale=0.0, mode="project"), R, atol=1e-7)

    R_proj = apply_strata_cvec_torch(R, v, scale=1.0, mode="project").reshape(5, 4, 2560)
    dots = (R_proj * v.reshape(1, 1, 2560)).sum(dim=-1)
    assert float(dots.abs().max()) < 1e-4


def test_method2_ridge_fisher_beats_mean_diff_under_anisotropic_noise() -> None:
    rng = np.random.default_rng(42)
    N, hc, D = 40, 4, 64
    # Signal only on dim 0 (+2 vs -2), massive anisotropic noise on dim 1 (std=15)
    win = rng.normal(0.0, 0.5, size=(N, hc, D)).astype(np.float32)
    fail = rng.normal(0.0, 0.5, size=(N, hc, D)).astype(np.float32)
    win[:, :, 0] += 1.5
    fail[:, :, 0] -= 1.5
    win[:, :, 1] += rng.normal(0.0, 15.0, size=(N, hc))
    fail[:, :, 1] += rng.normal(0.0, 15.0, size=(N, hc))

    out = compute_hc_shared_caa_directions(
        win.reshape(N, hc * D), fail.reshape(N, hc * D), hc=hc, n_embd=D, ridge_lambda=1.0
    )
    assert out["cohen_d_fisher_2560"] > out["cohen_d_mean_2560"]
    assert abs(out["ridge_fisher"][0]) > abs(out["mean_diff"][0])


def test_method3_grpo_zero_variance_filter_and_contamination_guard() -> None:
    rows = [
        {"task_id": "t_all_pass", "family": "f1", "passed": True, "messages": [{"role": "user", "content": "a"}]},
        {"task_id": "t_all_pass", "family": "f1", "passed": True, "messages": [{"role": "user", "content": "a"}]},
        {"task_id": "t_all_fail", "family": "f2", "passed": False, "messages": [{"role": "user", "content": "b"}]},
        {"task_id": "t_all_fail", "family": "f2", "passed": False, "messages": [{"role": "user", "content": "b"}]},
        {"task_id": "t_mixed", "family": "f3", "passed": True, "messages": [{"role": "user", "content": "c"}]},
        {"task_id": "t_mixed", "family": "f3", "passed": False, "messages": [{"role": "user", "content": "c"}]},
        {"task_id": "t_mixed", "family": "f3", "passed": False, "messages": [{"role": "user", "content": "c"}]},
    ]
    g = build_grpo_mixed_groups(rows, excluded_families={"eval_forbidden"})
    assert g["n_mixed_tasks"] == 1
    assert g["all_pass_tasks"] == ["t_all_pass"]
    assert g["all_fail_tasks"] == ["t_all_fail"]
    advs = [r["advantage"] for r in g["mixed_groups"]["t_mixed"]]
    assert abs(sum(advs)) < 1e-5
    assert advs[0] > 0 and advs[1] < 0 and advs[2] < 0

    with pytest.raises(AssertionError, match="CONTAMINATION BLOCKED"):
        build_grpo_mixed_groups(
            [{"task_id": "eval_forbidden", "family": "x", "passed": True, "messages": [{"role": "user", "content": "z"}]}],
            excluded_families={"eval_forbidden"},
        )


def test_method3_chunked_grpo_loss_matches_dense_and_respects_clip_invariant() -> None:
    torch.manual_seed(11)
    T, D, V = 16, 32, 113
    h_c = torch.randn(T, D, requires_grad=True)
    h_r = torch.randn(T, D)
    lm_w = torch.randn(V, D) * 0.1
    tgt = torch.randint(0, V, (T,))
    adv = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(T)], dtype=torch.float32)

    loss_ch, st = chunked_vocab_grpo_loss(h_c, h_r, tgt, adv, lm_w, clip_eps=0.15, kl_beta=0.35, chunk_size=31)

    # Exact dense reference
    lc = h_c @ lm_w.T
    lr = h_r @ lm_w.T
    log_pc = F.log_softmax(lc, dim=-1)
    log_pr = F.log_softmax(lr, dim=-1)
    ar = torch.arange(T)
    ratio = torch.exp(torch.clamp(log_pc[ar, tgt] - log_pr[ar, tgt], -5.0, 5.0))
    pg_ref = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.85, 1.15) * adv).mean()
    kl_ref = (log_pc.exp() * (log_pc - log_pr)).sum(dim=-1).mean()
    loss_ref = pg_ref + 0.35 * kl_ref

    assert abs(float(loss_ch.item()) - float(loss_ref.item())) < 1e-5
    assert abs(st["kl_loss"] - float(kl_ref.item())) < 1e-5
    loss_ch.backward()
    assert torch.isfinite(h_c.grad).all()

    # Identity point: h_c == h_r -> ratio == 1.0, kl == 0.0
    _, st0 = chunked_vocab_grpo_loss(h_r, h_r, tgt, adv, lm_w, clip_eps=0.15, kl_beta=0.35, chunk_size=31)
    assert abs(st0["mean_ratio"] - 1.0) < 1e-6
    assert abs(st0["kl_loss"]) < 1e-6


def test_method4_mtp_draft_vocab_invariants_and_coverage_gain(tmp_path: Path) -> None:
    # Build synthetic tokenizer vocab with ASCII code, Korean, special tokens, and foreign filler
    vocab = {}
    for i in range(64):
        vocab[f"tok_{i}"] = i
    vocab["=path"] = 64
    vocab["\u0120Fraction"] = 65
    vocab["서울"] = 66
    vocab["<|im_end|>"] = 67
    vocab["<think>"] = 68
    for i in range(69, 300):
        vocab[f"Ж_{i}"] = i  # rare foreign tokens

    vpath = tmp_path / "vocab.json"
    vpath.write_text(json.dumps(vocab), encoding="utf-8")
    # Stock draft vocab includes 0..59 and 100..250 (misses =path, Fraction, 서울, <|im_end|>, <think>!)
    stock_ids = list(range(60)) + list(range(100, 250))
    stock_p = tmp_path / "draft_vocab.bin"
    write_draft_vocab(stock_ids, stock_p, vocab_size=300)

    obs = {64: 50, 65: 40, 66: 30, 67: 20, 68: 20, 1: 100}
    res = build_coding_korean_draft_vocabs(
        vpath, stock_p, observed_token_counts=obs, compact_size=120, out_dir=tmp_path / "out"
    )
    assert res["stock_obs_coverage"] < 0.5
    assert res["extended"]["obs_coverage"] == 1.0
    assert res["compact"]["obs_coverage"] == 1.0
    assert res["compact"]["lm_head_gemv_speedup_ratio"] > 1.5

    # Verify binary format: strictly sorted, unique, valid range, special tokens included
    comp = read_draft_vocab(Path(res["compact"]["path"]))
    assert len(comp) == 120
    assert np.all(comp[:-1] < comp[1:])
    assert {64, 65, 66, 67, 68}.issubset(set(comp.tolist()))


def test_method1_cross_verify_codet_validity_filter_and_anti_regression_invariant() -> None:
    from fn_adapter.bench_hard_eval import HARD_AGENT_TASKS

    task = HARD_AGENT_TASKS[0]
    raw_reply = (
        "Here are tests:\n```python\n"
        "CONST = 1\n"
        "def helper(): return CONST\n"
        "def test_both_pass(): assert helper() == 1\n"
        "def test_hallucinated_bad(): assert False\n"
        "def test_only_b_passes(): assert True\n"
        "```\n"
    )
    code = extract_python_code_block(raw_reply)
    parts = split_pytest_functions(code)
    assert [n for n, _ in parts] == ["test_both_pass", "test_hallucinated_bad", "test_only_b_passes"]

    # 1. Public-pass dominance: if A fails public and B passes public, pick B immediately
    d1 = select_by_cross_verification(task, {"a.py": "1"}, False, {"a.py": "2"}, True, code)
    assert d1.chosen == "B" and d1.reason == "only_B_public_ok"

    # 2. CodeT validity filter + strict superiority for B
    def fake_runner(files, tsrc):
        if "test_hallucinated_bad" in tsrc:
            return False  # fails both -> filtered out!
        if "test_only_b_passes" in tsrc:
            return files.get("src/core.py") == "GOOD_B"
        return True

    d2 = select_by_cross_verification(
        task, {"src/core.py": "BUGGY_A"}, True, {"src/core.py": "GOOD_B"}, True, code, test_runner=fake_runner
    )
    assert d2.chosen == "B"
    assert d2.valid_tests == 2 and d2.pass_a == 1 and d2.pass_b == 2

    # 3. Anti-regression tie-breaker: equal valid scores retain zero-regression anchor A
    d3 = select_by_cross_verification(
        task, {"src/core.py": "GOOD_A"}, True, {"src/core.py": "GOOD_B"}, True, code, test_runner=lambda f, t: "bad" not in t
    )
    assert d3.chosen == "A" and d3.reason == "A_retained_anchor"

    # 4. General 3-candidate CodeT selection picks C when C strictly beats A & B, retains A on tie
    cands = [
        CandidatePatch("A_base", {"src/core.py": "A"}, True),
        CandidatePatch("B_super", {"src/core.py": "B"}, False),
        CandidatePatch("C_temp", {"src/core.py": "C"}, True),
    ]
    dm = select_best_candidate_codet(
        task, cands, code,
        test_runner=lambda f, t: False if "bad" in t else (f["src/core.py"] == "C" if "only_b" in t else True),
    )
    assert dm.chosen_name == "C_temp" and dm.scores_by_name == {"A_base": 1, "C_temp": 2}

    # 5. Bug-turned-property-test: unclosed fence + truncated tail + `from api import ...` (src/ PYTHONPATH)
    trunc = (
        "```python\n"
        "from api import hello\n"
        "def test_ok():\n"
        "    assert hello() == 42\n"
        "def test_cut_off():\n"
        "    x = [1, 2,\n"
    )
    rescued = split_pytest_functions(extract_python_code_block(trunc))
    assert [n for n, _ in rescued] == ["test_ok"]
    from fn_adapter.cross_verify_plugin import run_single_generated_test
    assert run_single_generated_test({"src/api.py": "def hello(): return 42\n"}, rescued[0][1]) is True



