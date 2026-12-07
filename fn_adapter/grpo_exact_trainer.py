"""Exact-Outcome Verifiable-Reward GRPO Primitives for IQ3_S Super-Adapters.

Implements Zero-Variance Group Filtering (`build_grpo_mixed_groups`) and exact chunked
full-vocabulary Clipped GRPO + reverse-KL loss (`chunked_vocab_grpo_loss`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch


def build_grpo_mixed_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    excluded_families: set[str] | frozenset[str] | None = None,
    min_group_size: int = 2,
) -> dict[str, Any]:
    """Group rollouts by `task_id`, enforce 0% eval contamination, and apply Zero-Variance Group Filtering."""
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
            (all_pass_tasks if mean_r >= 0.5 else all_fail_tasks).append(tid)
            continue
        advs = (rewards - mean_r) / (std_r + 1e-6)
        mixed_groups[tid] = [
            {
                **g,
                "rollout_idx": idx,
                "reward": float(r_val),
                "advantage": float(adv),
                "group_pass_rate": round(mean_r, 4),
            }
            for idx, (g, r_val, adv) in enumerate(zip(grp, rewards, advs))
        ]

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
    """Exact full-vocab chunked Clipped GRPO loss + exact reverse-KL anchor `KL(pi_cand || pi_ref)`."""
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
    log_ratio = torch.clamp((tgt_c - lse_c) - (tgt_r - lse_r), -5.0, 5.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()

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
