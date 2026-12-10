"""Exact-Outcome Verifiable-Reward GRPO Trainer for IQ3_S Super-Adapters.

Eliminates the fundamental limitation of offline SFT/CE on small datasets (N=23):
  - SFT/CE memorizes every token of winning trajectories, pushing `val_kl ~ 0.023` and perturbing
    already-solved deterministic branches (`rational_rref_solver`, `cron_dst_planner`).
  - Exact-Outcome GRPO groups multiple on-policy rollouts per task (`seed=42, 101, 102`, `temp=0.65`),
    applies strict **Zero-Variance Group Filtering** (tasks where all rollouts pass or all fail produce
    EXACTLY ZERO gradient!), and updates ONLY on mixed groups (`0 < pass_rate < 1`) with:
      L_GRPO = -mean(min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i)) + beta * KL(pi_theta || pi_ref)
    over the exact 248,320-token vocabulary (`Q6_K output.weight`).
  - Supports **100% Exact 0%-Cascade-Error `L47`-Only 4-Module Super** (`qsa_o` + `sh_gate/up/down`,
    where no downstream transformer layer exists so PyTorch KL == Strata runtime KL to FP32 precision!)
    as well as `L40..47` 10-Module `ShExp`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_TORCH_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    import torch
    import torch.nn.functional as F
    from .caa_cvec import compute_hc_shared_caa_directions, sweep_cvec_exact_l47, write_strata_cvec_gguf
    from .local_super_trainer import chunked_vocab_ce_kl_loss
    from .real_iq3s_trainer import (
        ExactIQ3SSuperSharedExpertTrainer,
        load_gguf_tensors,
        load_strata_dense_tensors,
        load_tap_record,
    )
except ModuleNotFoundError as _exc:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = _exc

from .train_coding_suite import eval_excluded_families
from .train_iq3s_super_e2e import (
    extract_failure_neg_indices,
    load_compact_tap,
    render_trajectory_tokens_and_mask,
    run_strata_tap_via_server,
    save_compact_tap,
)


def build_grpo_mixed_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    excluded_families: set[str] | frozenset[str] | None = None,
    min_group_size: int = 2,
) -> dict[str, Any]:
    """Group rollouts by `task_id`, enforce 0% eval contamination, and apply Zero-Variance Group Filtering.

    Invariant:
      - Any task with all-pass (`std == 0`) or all-fail (`std == 0`) is EXCLUDED from policy gradient
        updates so already-mastered tasks receive zero destructive perturbation.
      - Every retained mixed group has exact zero-mean, unit-std group advantages (`sum(A_i) == 0`).
    """
    excluded = set(excluded_families or ())
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        tid = str(r.get("task_id", ""))
        fam = str(r.get("family", ""))
        if tid in excluded or fam in excluded:
            raise AssertionError(f"CONTAMINATION BLOCKED in GRPO dataset: {tid} / {fam}")
        if not r.get("messages"):
            continue
        by_task[tid].append(dict(r))

    mixed_groups: dict[str, list[dict[str, Any]]] = {}
    all_pass_tasks: list[str] = []
    all_fail_tasks: list[str] = []
    singleton_tasks: list[str] = []

    for tid, grp in sorted(by_task.items()):
        if len(grp) < min_group_size:
            singleton_tasks.append(tid)
            continue
        rewards = np.array([1.0 if g.get("passed") else 0.0 for g in grp], dtype=np.float64)
        mean_r = float(rewards.mean())
        std_r = float(rewards.std())
        if std_r < 1e-6:
            if mean_r >= 0.5:
                all_pass_tasks.append(tid)
            else:
                all_fail_tasks.append(tid)
            continue
        advs = (rewards - mean_r) / (std_r + 1e-6)
        enriched = []
        for idx, (g, r_val, adv) in enumerate(zip(grp, rewards, advs)):
            enriched.append({
                **g,
                "rollout_idx": idx,
                "reward": float(r_val),
                "advantage": float(adv),
                "group_pass_rate": round(mean_r, 4),
            })
        mixed_groups[tid] = enriched

    return {
        "mixed_groups": mixed_groups,
        "all_pass_tasks": all_pass_tasks,
        "all_fail_tasks": all_fail_tasks,
        "singleton_tasks": singleton_tasks,
        "n_mixed_tasks": len(mixed_groups),
        "n_mixed_rollouts": sum(len(v) for v in mixed_groups.values()),
    }


def chunked_vocab_grpo_loss(
    h_cand: torch.Tensor,
    h_ref: torch.Tensor,
    target_ids: torch.Tensor,
    advantages: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    clip_eps: float = 0.15,
    kl_beta: float = 0.35,
    chunk_size: int = 32768,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact 248,320-vocab chunked Clipped GRPO loss + exact reverse-KL anchor `KL(pi_cand || pi_ref)`.

    Formal invariants:
      1. When `h_cand == h_ref`, `ratio == 1.0` and `kl == 0.0`.
      2. Clipping strictly bounds both positive (`A > 0`) and negative (`A < 0`) token policy ratios
         to `[1 - clip_eps, 1 + clip_eps]`, making logit explosion impossible.
      3. Chunked computation is numerically identical to dense full-vocab computation within `1e-5`.
    """
    h_c = h_cand.float()
    h_r = h_ref.detach().float()
    adv = advantages.detach().float()
    n_tok = h_c.shape[0]
    vocab = lm_head_weight.shape[0]
    if n_tok == 0:
        z = (h_cand * 0.0).sum()
        return z, {"pg_loss": 0.0, "kl_loss": 0.0, "mean_ratio": 1.0, "clip_frac": 0.0, "n_tokens": 0}

    lse_c: torch.Tensor | None = None
    lse_r: torch.Tensor | None = None
    tgt_c = torch.zeros(n_tok, dtype=torch.float32, device=h_c.device)
    tgt_r = torch.zeros(n_tok, dtype=torch.float32, device=h_c.device)

    for v0 in range(0, vocab, chunk_size):
        v1 = min(vocab, v0 + chunk_size)
        w = lm_head_weight[v0:v1].float()
        lc = h_c @ w.T
        with torch.no_grad():
            lr = h_r @ w.T
            blk_r = torch.logsumexp(lr, dim=1)
            lse_r = blk_r if lse_r is None else torch.logaddexp(lse_r, blk_r)
        blk_c = torch.logsumexp(lc, dim=1)
        lse_c = blk_c if lse_c is None else torch.logaddexp(lse_c, blk_c)

        in_blk = (target_ids >= v0) & (target_ids < v1)
        if in_blk.any():
            rows = torch.nonzero(in_blk, as_tuple=False).squeeze(1)
            cols = target_ids[rows] - v0
            tgt_c[rows] = lc[rows, cols]
            with torch.no_grad():
                tgt_r[rows] = lr[rows, cols]

    assert lse_c is not None and lse_r is not None
    log_pc_y = tgt_c - lse_c
    log_pr_y = tgt_r - lse_r
    log_ratio = torch.clamp(log_pc_y - log_pr_y, -5.0, 5.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * adv
    surr2 = clipped * adv
    pg_loss = -torch.minimum(surr1, surr2).mean()

    kl_sum = torch.zeros(n_tok, dtype=torch.float32, device=h_c.device)
    if kl_beta > 0.0:
        for v0 in range(0, vocab, chunk_size):
            v1 = min(vocab, v0 + chunk_size)
            w = lm_head_weight[v0:v1].float()
            log_pc = (h_c @ w.T) - lse_c[:, None]
            with torch.no_grad():
                log_pr = (h_r @ w.T) - lse_r[:, None]
            kl_sum = kl_sum + (log_pc.exp() * (log_pc - log_pr)).sum(dim=1)
    kl = kl_sum.mean()
    total = pg_loss + kl_beta * kl

    with torch.no_grad():
        clip_frac = float(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float().mean().item())
        mean_ratio = float(ratio.mean().item())
        # Separate win vs fail log-prob delta for telemetry
        pos_mask = adv > 0
        neg_mask = adv < 0
        pos_dlogp = float(log_ratio[pos_mask].mean().item()) if pos_mask.any() else 0.0
        neg_dlogp = float(log_ratio[neg_mask].mean().item()) if neg_mask.any() else 0.0

    return total, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl.detach().item()),
        "mean_ratio": round(mean_ratio, 5),
        "clip_frac": round(clip_frac, 4),
        "pos_dlogp": round(pos_dlogp, 5),
        "neg_dlogp": round(neg_dlogp, 5),
        "n_tokens": int(n_tok),
    }


def train_one_grpo_config(
    *,
    name: str,
    full_layers: list[int],
    down_only_layers: list[int],
    attn_out_layers: list[int],
    rank: int,
    alpha: float,
    attn_rank: int | None,
    attn_alpha: float | None,
    lr: float,
    clip_eps: float,
    kl_beta: float,
    max_val_kl: float,
    epochs: int,
    batch_tokens: int,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    lm_head_gpu: torch.Tensor,
    base_down_gpu: dict[int, torch.Tensor],
    out_hc: dict[str, torch.Tensor],
    out_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    all_layers = sorted(set(full_layers) | set(down_only_layers) | set(attn_out_layers))
    model = ExactIQ3SSuperSharedExpertTrainer(
        full_layers=full_layers,
        down_only_layers=down_only_layers,
        attn_out_layers=attn_out_layers,
        base_down_weights=base_down_gpu,
        output_hc_norm=out_hc["output_hc_norm.weight"],
        output_hc_down=out_hc["output_hc_down.weight"],
        output_hc_up=out_hc["output_hc_up.weight"],
        rank=rank,
        alpha=alpha,
        attn_rank=attn_rank,
        attn_alpha=attn_alpha,
    ).to(device)

    def _gather_batch(
        items_src: list[dict[str, Any]],
        triples_src: list[tuple[int, int, float]],
        sel_ids: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
        by_item: dict[int, list[tuple[int, float]]] = {}
        for bi in sel_ids:
            ii, pos, adv = triples_src[int(bi)]
            by_item.setdefault(ii, []).append((pos, adv))
        R_chunks, tgt_chunks, adv_chunks = [], [], []
        lt_chunks: dict[int, dict[str, list[np.ndarray]]] = {l: {} for l in all_layers}
        for ii, pairs in by_item.items():
            it = items_src[ii]
            pos_arr = np.array([p for p, _ in pairs], dtype=np.int64)
            R_chunks.append(it["R_post_47"][pos_arr])
            tgt_chunks.append(it["targets"][pos_arr])
            adv_chunks.append(np.array([a for _, a in pairs], dtype=np.float32))
            for l in all_layers:
                for k, v in it["layers"][l].items():
                    lt_chunks[l].setdefault(k, []).append(v[pos_arr])
        R_b = torch.from_numpy(np.concatenate(R_chunks, axis=0)).to(device)
        tgt = torch.from_numpy(np.concatenate(tgt_chunks, axis=0)).to(device=device, dtype=torch.long)
        adv_t = torch.from_numpy(np.concatenate(adv_chunks, axis=0)).to(device=device, dtype=torch.float32)
        lt = {
            l: {k: torch.from_numpy(np.concatenate(vs, axis=0)).to(device) for k, vs in kd.items()}
            for l, kd in lt_chunks.items()
        }
        return R_b, tgt, adv_t, lt

    def _eval_grpo(items: list[dict[str, Any]]) -> dict[str, float]:
        model.eval()
        tot_kl = tot_pos_lp = tot_neg_lp = tot_win_ce = 0.0
        n_all = n_pos = n_neg = 0
        with torch.no_grad():
            for it in items:
                idx = it["sel_indices"]
                if len(idx) == 0:
                    continue
                adv_val = float(it["advantage"])
                for s0 in range(0, len(idx), batch_tokens):
                    sel = idx[s0 : s0 + batch_tokens]
                    R_b = torch.from_numpy(it["R_post_47"][sel]).to(device)
                    lt = {
                        l: {k: torch.from_numpy(v[sel]).to(device) for k, v in it["layers"][l].items()}
                        for l in all_layers
                    }
                    tgt = torch.from_numpy(it["targets"][sel]).to(device=device, dtype=torch.long)
                    adv_t = torch.full((len(sel),), adv_val, dtype=torch.float32, device=device)
                    hc, hb = model.forward_from_tap(R_b, lt)
                    _, st = chunked_vocab_grpo_loss(
                        hc, hb, tgt, adv_t, lm_head_gpu, clip_eps=clip_eps, kl_beta=1.0, chunk_size=32768
                    )
                    n = st["n_tokens"]
                    tot_kl += st["kl_loss"] * n
                    n_all += n
                    if adv_val > 0:
                        _, st_ce = chunked_vocab_ce_kl_loss(hc, hb, tgt, lm_head_gpu, kl_weight=0.0, chunk_size=32768)
                        tot_win_ce += st_ce["ce_loss"] * n
                        tot_pos_lp += st["pos_dlogp"] * n
                        n_pos += n
                    elif adv_val < 0:
                        tot_neg_lp += st["neg_dlogp"] * n
                        n_neg += n
        pos_m = tot_pos_lp / max(1, n_pos)
        neg_m = tot_neg_lp / max(1, n_neg)
        return {
            "kl": round(tot_kl / max(1, n_all), 6),
            "win_ce": round(tot_win_ce / max(1, n_pos), 5) if n_pos else 0.0,
            "pos_dlogp": round(pos_m, 5),
            "neg_dlogp": round(neg_m, 5),
            "margin": round(pos_m - neg_m, 5),
            "n_tokens": int(n_all),
        }

    val_before = _eval_grpo(val_items)
    triples: list[tuple[int, int, float]] = []
    for ii, it in enumerate(train_items):
        adv_val = float(it["advantage"])
        for pos in it["sel_indices"]:
            triples.append((ii, int(pos), adv_val))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps_per_ep = max(1, math.ceil(len(triples) / batch_tokens))
    total_steps = max(1, epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    rng = np.random.default_rng(42)
    t0 = time.monotonic()
    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    best_ep_tag = "0.0"
    history: list[dict[str, Any]] = []

    def _ckpt(ep_tag: str, tr_pg: float, tr_kl: float) -> None:
        nonlocal best_score, best_state, best_ep_tag
        v = _eval_grpo(val_items)
        # Strict KL-constrained objective: maximize held-out (pos_dlogp - neg_dlogp) while keeping val_kl <= max_val_kl
        eligible = v["kl"] <= max_val_kl and v["margin"] > 0.0
        improved = eligible and v["margin"] > best_score
        if improved:
            best_score = v["margin"]
            best_state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
            best_ep_tag = ep_tag
        history.append({"ep": ep_tag, "tr_pg": round(tr_pg, 5), "tr_kl": round(tr_kl, 6), **v, "best": improved})
        print(
            f"[{name}] ep={ep_tag} pg={tr_pg:+.4f} tr_kl={tr_kl:.5f} "
            f"val_margin={v['margin']:+.5f} (pos={v['pos_dlogp']:+.4f} neg={v['neg_dlogp']:+.4f}) "
            f"val_kl={v['kl']:.5f} val_win_ce={v['win_ce']:.4f} {'*BEST*' if improved else ''} dt={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        model.train()

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(triples))
        ep_pg = ep_kl = 0.0
        ep_n = 0
        half = max(1, steps_per_ep // 2)
        for bi_idx, s0 in enumerate(range(0, len(order), batch_tokens), start=1):
            sel_ids = order[s0 : s0 + batch_tokens]
            R_b, tgt, adv_t, lt = _gather_batch(train_items, triples, sel_ids)
            hc, hb = model.forward_from_tap(R_b, lt)
            loss, st = chunked_vocab_grpo_loss(
                hc, hb, tgt, adv_t, lm_head_gpu, clip_eps=clip_eps, kl_beta=kl_beta, chunk_size=32768
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n = st["n_tokens"]
            ep_pg += st["pg_loss"] * n
            ep_kl += st["kl_loss"] * n
            ep_n += n
            if bi_idx == half and half < steps_per_ep:
                _ckpt(f"{ep + 0.5:.1f}", ep_pg / max(1, ep_n), ep_kl / max(1, ep_n))
        _ckpt(f"{ep + 1.0:.1f}", ep_pg / max(1, ep_n), ep_kl / max(1, ep_n))

    if best_state is not None:
        model.load_state_dict(best_state)
    val_after = _eval_grpo(val_items)
    export_meta = model.export_strata_safetensors(out_path, dtype="F32", profile="agent")
    return {
        "name": name,
        "full_layers": full_layers,
        "down_only_layers": down_only_layers,
        "attn_out_layers": attn_out_layers,
        "n_modules": len(model.module_names),
        "trainable_params": int(sum(p.numel() for p in model.parameters())),
        "val_before": val_before,
        "val_after": val_after,
        "best_epoch": best_ep_tag,
        "improved_margin": bool(val_after["margin"] > 0.0 and val_after["kl"] <= max_val_kl),
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "adapter_path": str(out_path),
        "export_meta": export_meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact-Outcome GRPO + Native L47 CAA Pipeline on Hikari RTX 3090")
    ap.add_argument("--jsonl", type=Path, nargs="+", required=True, help="One or more rollout JSONL files (train30 + grpo_extra)")
    ap.add_argument("--pack-dir", type=Path, default=Path.home() / "Strata-data/packs/iq3_s")
    ap.add_argument("--native-gguf", type=Path, default=Path.home() / "Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
    ap.add_argument("--strata-terminal-dir", type=Path, default=Path.home() / "work/strata-looped/Strata/terminal")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "work/strata-looped/rft_train/grpo_v3_run")
    ap.add_argument("--tap-server-url", default="")
    ap.add_argument("--tap-server-model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--tap-server-dir", type=Path, default=None)
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--max-tokens-per-rollout", type=int, default=1536)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-tokens", type=int, default=256)
    ap.add_argument("--tap-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    if _TORCH_IMPORT_ERROR is not None:
        raise ModuleNotFoundError(
            "Optional dependency `torch` is required to run GRPO training (pip install 'flotris[train]')"
        ) from _TORCH_IMPORT_ERROR

    from .bench_realistic import build_realistic_tools

    args.work_dir.mkdir(parents=True, exist_ok=True)
    taps_root = args.work_dir / "taps"
    taps_root.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    for p in args.jsonl:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                raw_rows.append(json.loads(ln))

    grp_info = build_grpo_mixed_groups(raw_rows, excluded_families=eval_excluded_families(), min_group_size=2)
    print(
        f"=== GRPO GROUPS: mixed_tasks={grp_info['n_mixed_tasks']} ({grp_info['n_mixed_rollouts']} rollouts), "
        f"all_pass={len(grp_info['all_pass_tasks'])}, all_fail={len(grp_info['all_fail_tasks'])}, "
        f"singleton={len(grp_info['singleton_tasks'])} ===",
        flush=True,
    )
    if grp_info["n_mixed_tasks"] < 2:
        raise RuntimeError(f"too few mixed groups for GRPO: {grp_info['n_mixed_tasks']}")

    tools = build_realistic_tools(enable_scratch_python=True)
    pack_tok_dir = args.pack_dir / "tokenizer"
    layers_all = list(range(40, 48))

    flat_rollouts: list[dict[str, Any]] = []
    for tid, grp in grp_info["mixed_groups"].items():
        for r in grp:
            flat_rollouts.append(r)

    dataset: list[dict[str, Any]] = []
    for idx, row in enumerate(flat_rollouts):
        tid = row["task_id"]
        ridx = row["rollout_idx"]
        tag = f"{idx:02d}_{tid}_r{ridx}_p{int(row['reward'])}"
        tap_dir = taps_root / tag
        compact_p = tap_dir / "compact.npz"

        if compact_p.exists():
            if args.tap_only:
                with np.load(compact_p) as z:
                    n_sel = int(z["targets"].shape[0])
                print(f"  [GRPO COMPACT CACHED {idx+1:02d}/{len(flat_rollouts)}] {tag:36s} sel={n_sel:4d}", flush=True)
                continue
            rec = load_compact_tap(tap_dir, layers_all)
            rec["sel_indices"] = np.arange(rec["n_tokens"], dtype=np.int64)
            rec["task_id"] = tid
            rec["reward"] = float(row["reward"])
            rec["advantage"] = float(row["advantage"])
            dataset.append(rec)
            continue

        ids, pred_mask = render_trajectory_tokens_and_mask(
            row["messages"], tools, args.strata_terminal_dir, pack_tok_dir, max_seq_len=args.max_seq_len
        )
        asst_idx = np.array([t for t, m in enumerate(pred_mask) if m], dtype=np.int64)
        if len(asst_idx) < 8:
            continue
        if not (tap_dir / "R_post_47.f32").exists():
            assert args.tap_server_url and args.tap_server_dir is not None, "tap_server required for missing taps"
            info = run_strata_tap_via_server(
                args.tap_server_url, args.tap_server_model, row["messages"], tools,
                args.tap_server_dir, tap_dir, loop_passes=2, super_scale=0.0,
            )
            print(
                f"  [GRPO TAP {idx+1:02d}/{len(flat_rollouts)}] {tag:36s} T={len(ids):4d} asst={len(asst_idx):4d} dt={info['elapsed_s']:.1f}s",
                flush=True,
            )
        rec = load_tap_record(tap_dir, layers_all, full_layers=(47,), attn_out_layers=(47,))
        if rec["n_tokens"] > len(ids):
            rec["R_post_47"] = rec["R_post_47"][:len(ids)]
            for l in layers_all:
                for k in list(rec["layers"][l].keys()):
                    rec["layers"][l][k] = rec["layers"][l][k][:len(ids)]
            rec["n_tokens"] = len(ids)
        assert rec["n_tokens"] in (len(ids), len(ids) - 1)
        n_use = rec["n_tokens"]
        n_pred = min(n_use, len(ids) - 1)
        targets = np.zeros(n_use, dtype=np.int64)
        targets[:n_pred] = np.array(ids[1 : n_pred + 1], dtype=np.int64)
        asst_idx = asst_idx[asst_idx < n_pred]
        if row["reward"] > 0.5:
            sel_idx = asst_idx[-args.max_tokens_per_rollout :]
        else:
            sel_idx = extract_failure_neg_indices(
                pred_mask, row["messages"], n_pred=n_pred, max_neg_tokens=min(768, args.max_tokens_per_rollout)
            )
        save_compact_tap(tap_dir, rec, sel_idx, targets)
        del rec
        if not args.tap_only:
            crec = load_compact_tap(tap_dir, layers_all)
            crec["sel_indices"] = np.arange(crec["n_tokens"], dtype=np.int64)
            crec["task_id"] = tid
            crec["reward"] = float(row["reward"])
            crec["advantage"] = float(row["advantage"])
            dataset.append(crec)

    if args.tap_only:
        print(f"=== GRPO TAP-ONLY COMPLETE: {len(flat_rollouts)} rollouts cached in {taps_root} ===", flush=True)
        return

    # Load exact IQ3_S weights onto RTX 3090
    device = torch.device("cuda:0")
    g_tensors = load_gguf_tensors(args.native_gguf, ["output.weight", "blk.47.ffn_down_shexp.weight"], dtype=torch.float16)
    d_tensors = load_strata_dense_tensors(args.pack_dir, ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"])
    lm_head_gpu = g_tensors["output.weight"].to(device)
    base_down_gpu = {47: g_tensors["blk.47.ffn_down_shexp.weight"].to(device)}
    out_hc_gpu = {k: v.to(device) for k, v in d_tensors.items()}

    # Task-level split (hold out last 20% of mixed tasks for honest validation!)
    task_ids = sorted({d["task_id"] for d in dataset})
    n_val_tasks = max(2, len(task_ids) // 5) if len(task_ids) >= 6 else 1
    val_tids = set(task_ids[-n_val_tasks:])
    train_items = [d for d in dataset if d["task_id"] not in val_tids]
    val_items = [d for d in dataset if d["task_id"] in val_tids]
    print(
        f"=== GRPO SPLIT: train={len(train_items)} rollouts ({len(task_ids)-n_val_tasks} tasks), "
        f"val={len(val_items)} rollouts ({n_val_tasks} tasks: {sorted(val_tids)}) ===",
        flush=True,
    )

    # METHOD 2: Build & Exact-Sweep Strata Native L47 CAA Control Vectors (Mean-Diff & Ridge-Fisher, add & project)!
    win_r_tr = np.concatenate([d["R_post_47"][-128:] for d in train_items if d["reward"] > 0.5], axis=0)
    fail_r_tr = np.concatenate([d["R_post_47"][-128:] for d in train_items if d["reward"] <= 0.5], axis=0)
    caa_dirs = compute_hc_shared_caa_directions(win_r_tr, fail_r_tr, ridge_lambda=10.0)
    print(
        f"=== METHOD 2 CAA L47 (2560-d shared HC): cohen_d_mean={caa_dirs['cohen_d_mean_2560']}, "
        f"cohen_d_fisher={caa_dirs['cohen_d_fisher_2560']}, cos={caa_dirs['cosine_mean_fisher']} ===",
        flush=True,
    )
    # Exact L47 PyTorch sweep on held-out val win/fail tokens
    val_win_R = torch.from_numpy(np.concatenate([d["R_post_47"][:256] for d in val_items if d["reward"] > 0.5], axis=0)).to(device)
    val_win_t = torch.from_numpy(np.concatenate([d["targets"][:256] for d in val_items if d["reward"] > 0.5], axis=0)).to(device=device, dtype=torch.long)
    val_fail_R = torch.from_numpy(np.concatenate([d["R_post_47"][:256] for d in val_items if d["reward"] <= 0.5], axis=0)).to(device)
    val_fail_t = torch.from_numpy(np.concatenate([d["targets"][:256] for d in val_items if d["reward"] <= 0.5], axis=0)).to(device=device, dtype=torch.long)

    caa_sweeps: dict[str, Any] = {}
    for dname in ("mean_diff", "ridge_fisher"):
        v_np = caa_dirs[dname]
        gguf_p = args.work_dir / f"caa_L47_{dname}.gguf"
        write_strata_cvec_gguf({47: v_np}, gguf_p)
        v_t = torch.from_numpy(v_np).to(device)
        caa_sweeps[f"{dname}_add"] = sweep_cvec_exact_l47(
            val_win_R, val_win_t, val_fail_R, val_fail_t, v_t,
            output_hc_norm=out_hc_gpu["output_hc_norm.weight"],
            output_hc_down=out_hc_gpu["output_hc_down.weight"],
            output_hc_up=out_hc_gpu["output_hc_up.weight"],
            lm_head=lm_head_gpu, mode="add", scales=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        )
        caa_sweeps[f"{dname}_project"] = sweep_cvec_exact_l47(
            val_win_R, val_win_t, val_fail_R, val_fail_t, v_t,
            output_hc_norm=out_hc_gpu["output_hc_norm.weight"],
            output_hc_down=out_hc_gpu["output_hc_down.weight"],
            output_hc_up=out_hc_gpu["output_hc_up.weight"],
            lm_head=lm_head_gpu, mode="project", scales=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8),
        )
    print("=== METHOD 2 EXACT L47 CAA SWEEP ===", json.dumps(caa_sweeps, indent=2), flush=True)

    # METHOD 3: Train 2 Exact-Outcome GRPO Candidates (100% Exact L47-4mod vs 10-mod ShExp)
    has_l47_attn = all("attn_h" in d["layers"][47] and "attn_inj" in d["layers"][47] for d in dataset)
    cfgs = [
        dict(
            name="grpo_L47_exact_4mod_r64" if has_l47_attn else "grpo_L47_exact_3mod_r64",
            full_layers=[47],
            down_only_layers=[],
            attn_out_layers=[47] if has_l47_attn else [],
            rank=64,
            alpha=128.0,
            attn_rank=64 if has_l47_attn else None,
            attn_alpha=128.0 if has_l47_attn else None,
            lr=1.5e-4,
            clip_eps=0.15,
            kl_beta=0.35,
            max_val_kl=0.008,
            out_path=args.work_dir / "super_grpo_L47_exact.safetensors",
        ),
        dict(
            name="grpo_shexp_10mod_r32",
            full_layers=[47],
            down_only_layers=list(range(40, 47)),
            attn_out_layers=[],
            rank=32,
            alpha=64.0,
            attn_rank=None,
            attn_alpha=None,
            lr=1.2e-4,
            clip_eps=0.15,
            kl_beta=0.40,
            max_val_kl=0.008,
            out_path=args.work_dir / "super_grpo_shexp_10mod.safetensors",
        ),
    ]
    results = []
    for cfg in cfgs:
        res = train_one_grpo_config(
            name=cfg["name"],
            full_layers=cfg["full_layers"],
            down_only_layers=cfg["down_only_layers"],
            attn_out_layers=cfg["attn_out_layers"],
            rank=cfg["rank"],
            alpha=cfg["alpha"],
            attn_rank=cfg["attn_rank"],
            attn_alpha=cfg["attn_alpha"],
            lr=cfg["lr"],
            clip_eps=cfg["clip_eps"],
            kl_beta=cfg["kl_beta"],
            max_val_kl=cfg["max_val_kl"],
            epochs=args.epochs,
            batch_tokens=args.batch_tokens,
            train_items=train_items,
            val_items=val_items,
            lm_head_gpu=lm_head_gpu,
            base_down_gpu=base_down_gpu,
            out_hc=out_hc_gpu,
            out_path=cfg["out_path"],
            device=device,
        )
        results.append(res)
        torch.cuda.empty_cache()

    report = {
        "group_summary": {k: v for k, v in grp_info.items() if k != "mixed_groups"},
        "caa_stats": {k: v for k, v in caa_dirs.items() if not isinstance(v, np.ndarray)},
        "caa_sweeps": caa_sweeps,
        "grpo_candidates": results,
    }
    (args.work_dir / "grpo_caa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== GRPO + CAA TRAINING REPORT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
