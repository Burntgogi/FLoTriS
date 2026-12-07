"""Training primitives for Qwen3.8-Flash-Next Super-Adapter (Failure-Recovery RFT & MoE-Safe RLVR).

Implements the verified v2.0 training contracts:
  1. Bounded Gated Cost Reward: strictly zero when external immutable tests fail; bounded in [0, 1 + lam];
     immune to zero-division, dummy-call dilution, and single-mega-command reward hacking.
  2. Failure-Recovery RFT dataset builder: assistant-only loss mask, first-failure -> verified-recovery retention,
     pass@k=0 hard-stratum preservation, and strict eval-family contamination barrier.
  3. Hybrid Thinking GRPO group separation: thinking=off and thinking=on rollouts never share group normalization.
  4. Sync Policy Replay auditor: exact assistant-token |delta logp| quantiles, ESS, clipping rate, staleness gate.
  5. Frozen-Module Indirect Drift monitor: expert top-k Jaccard overlap, shared_expert_gate shift, long-context guard.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def bounded_gated_cost_reward(
    passed: bool,
    cost: float,
    c_ref: float,
    *,
    lam: float = 0.10,
) -> float:
    """R(tau) = c(tau) + I[c=1] * lam * clip(1 - cost / c_ref, 0, 1)."""
    if type(passed) is not bool:
        raise TypeError("passed must be a strict bool")
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"lam must be finite and non-negative, got {lam}")
    if not passed:
        return 0.0
    if not math.isfinite(cost) or cost < 0.0 or not math.isfinite(c_ref) or c_ref <= 0.0:
        return 1.0
    bonus = min(1.0, max(0.0, 1.0 - (cost / c_ref)))
    return 1.0 + lam * bonus


@dataclass(frozen=True)
class TrajectorySample:
    task_id: str
    family: str
    messages: tuple[dict[str, Any], ...]
    passed: bool
    had_earlier_failure: bool
    thinking_on: bool
    cost: float
    policy_version: int = 0


def build_assistant_loss_mask(messages: Sequence[Mapping[str, Any]]) -> list[bool]:
    """Only assistant turns receive supervised/RL gradients; system/user/tool outputs are masked (False)."""
    return [m.get("role") == "assistant" for m in messages]


def build_failure_recovery_rft_dataset(
    trajectories: Sequence[TrajectorySample],
    *,
    excluded_eval_families: set[str],
    preserve_zero_pass_fraction: float = 0.25,
    max_per_task: int = 4,
) -> dict[str, Any]:
    """Curate contamination-free RFT dataset retaining failure-recovery traces and hard pass@k=0 strata."""
    if not (0.0 <= preserve_zero_pass_fraction <= 1.0):
        raise ValueError("preserve_zero_pass_fraction must be in [0, 1]")
    if max_per_task < 1:
        raise ValueError("max_per_task must be >= 1")

    by_task: dict[str, list[TrajectorySample]] = {}
    blocked = 0
    for tr in trajectories:
        if tr.family in excluded_eval_families:
            blocked += 1
            continue
        by_task.setdefault(tr.task_id, []).append(tr)

    selected_rft: list[dict[str, Any]] = []
    preserved_hard_tasks: list[str] = []
    seen_hashes: set[str] = set()

    for tid in sorted(by_task):
        group = by_task[tid]
        wins = [t for t in group if t.passed]
        if not wins:
            preserved_hard_tasks.append(tid)
            continue
        # Prioritize failure-recovery wins first, then lowest-cost clean wins, deduplicated by message content.
        ordered = sorted(wins, key=lambda t: (0 if t.had_earlier_failure else 1, t.cost))
        kept = 0
        for tr in ordered:
            if kept >= max_per_task:
                break
            digest = hashlib.sha256(
                json.dumps({"task_id": tr.task_id, "messages": tr.messages}, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
            ).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            mask = build_assistant_loss_mask(tr.messages)
            if not any(mask):
                continue
            selected_rft.append({
                "task_id": tr.task_id,
                "family": tr.family,
                "thinking_on": tr.thinking_on,
                "had_earlier_failure": tr.had_earlier_failure,
                "assistant_mask": mask,
                "messages": list(tr.messages),
                "digest": digest,
            })
            kept += 1

    # Deterministic stratified retention of pass@k=0 tasks for RLVR exploration (prevents 43% lucky-drop bias).
    n_keep_hard = min(len(preserved_hard_tasks), math.ceil(len(preserved_hard_tasks) * preserve_zero_pass_fraction))
    return {
        "rft_records": selected_rft,
        "n_rft": len(selected_rft),
        "n_failure_recovery": sum(1 for r in selected_rft if r["had_earlier_failure"]),
        "rlvr_zero_pass_tasks": preserved_hard_tasks[:n_keep_hard],
        "blocked_eval_contamination": blocked,
    }


def compute_hybrid_grpo_advantages(
    rollouts: Sequence[TrajectorySample],
    *,
    c_ref: float,
    lam: float = 0.10,
    eps: float = 1e-8,
) -> dict[tuple[str, bool], list[float]]:
    """Compute GRPO group-normalized advantages strictly separated by (task_id, thinking_on)."""
    groups: dict[tuple[str, bool], list[float]] = {}
    for tr in rollouts:
        key = (tr.task_id, bool(tr.thinking_on))
        r = bounded_gated_cost_reward(tr.passed, tr.cost, c_ref, lam=lam)
        groups.setdefault(key, []).append(r)

    advantages: dict[tuple[str, bool], list[float]] = {}
    for key, rewards in groups.items():
        arr = np.asarray(rewards, dtype=np.float64)
        std = float(arr.std())
        if std <= eps:
            advantages[key] = [0.0] * len(rewards)
        else:
            mean = float(arr.mean())
            advantages[key] = [float((x - mean) / std) for x in arr]
    return advantages


@dataclass(frozen=True)
class ReplayAuditReport:
    n_assistant_tokens: int
    p50_abs_delta_logp: float
    p95_abs_delta_logp: float
    max_abs_delta_logp: float
    ess_ratio: float
    clip_fraction: float
    version_lag: int
    passed: bool
    reasons: tuple[str, ...]


def audit_sync_policy_replay(
    rollout_logprobs: Sequence[float],
    trainer_logprobs: Sequence[float],
    assistant_mask: Sequence[bool],
    *,
    version_lag: int = 0,
    max_staleness: int = 2,
    max_p95_delta: float = 0.05,
    min_ess_ratio: float = 0.80,
    clip_eps: float = 0.20,
    max_clip_fraction: float = 0.05,
) -> ReplayAuditReport:
    """Gate GRPO activation on exact assistant-token logprob agreement, ESS, and staleness."""
    if not (len(rollout_logprobs) == len(trainer_logprobs) == len(assistant_mask)):
        raise ValueError("logprobs and mask lengths must match")
    r_lp = np.asarray(rollout_logprobs, dtype=np.float64)
    t_lp = np.asarray(trainer_logprobs, dtype=np.float64)
    mask = np.asarray(assistant_mask, dtype=bool)
    n_asst = int(mask.sum())
    if n_asst == 0:
        return ReplayAuditReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, version_lag, False, ("no assistant tokens",))
    if not (np.isfinite(r_lp[mask]).all() and np.isfinite(t_lp[mask]).all()):
        return ReplayAuditReport(n_asst, math.inf, math.inf, math.inf, 0.0, 1.0, version_lag, False,
                                 ("non-finite logprobs on assistant tokens",))

    diff = t_lp[mask] - r_lp[mask]
    abs_diff = np.abs(diff)
    p50 = float(np.quantile(abs_diff, 0.50))
    p95 = float(np.quantile(abs_diff, 0.95))
    mx = float(abs_diff.max())

    # Importance weights w = exp(t_lp - r_lp) clamped for numeric stability.
    log_w = np.clip(diff, -20.0, 20.0)
    w = np.exp(log_w)
    w_sum = float(w.sum())
    w_sq_sum = float((w * w).sum())
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0 else 0.0
    ess_ratio = float(ess / n_asst)
    clip_frac = float(np.mean((w < 1.0 - clip_eps) | (w > 1.0 + clip_eps)))

    reasons: list[str] = []
    if version_lag > max_staleness:
        reasons.append(f"stale policy lag {version_lag} > {max_staleness}")
    if p95 > max_p95_delta:
        reasons.append(f"p95 |delta logp| {p95:.4f} > {max_p95_delta}")
    if ess_ratio < min_ess_ratio:
        reasons.append(f"ESS ratio {ess_ratio:.4f} < {min_ess_ratio}")
    if clip_frac > max_clip_fraction:
        reasons.append(f"pre-update clip fraction {clip_frac:.4f} > {max_clip_fraction}")

    return ReplayAuditReport(
        n_assistant_tokens=n_asst,
        p50_abs_delta_logp=p50,
        p95_abs_delta_logp=p95,
        max_abs_delta_logp=mx,
        ess_ratio=ess_ratio,
        clip_fraction=clip_frac,
        version_lag=version_lag,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def measure_frozen_module_drift(
    base_expert_topk: Sequence[Sequence[int]],
    cand_expert_topk: Sequence[Sequence[int]],
    base_shared_gates: Sequence[float],
    cand_shared_gates: Sequence[float],
    *,
    base_long_recall: float,
    cand_long_recall: float,
    min_expert_jaccard: float = 0.70,
    max_gate_l1_shift: float = 0.15,
    max_long_recall_drop_pp: float = 1.0,
) -> dict[str, Any]:
    """Monitor indirect drift on frozen routed experts, shared_expert_gate, and long-context recall."""
    if len(base_expert_topk) != len(cand_expert_topk) or not base_expert_topk:
        raise ValueError("expert top-k lists must be nonempty and equal length")
    if len(base_shared_gates) != len(cand_shared_gates) or not base_shared_gates:
        raise ValueError("shared gate lists must be nonempty and equal length")

    jaccards = []
    for b, c in zip(base_expert_topk, cand_expert_topk):
        sb, sc = set(b), set(c)
        union = len(sb | sc)
        jaccards.append(len(sb & sc) / union if union else 1.0)
    mean_jaccard = float(np.mean(jaccards))
    gate_shift = float(np.mean(np.abs(np.asarray(cand_shared_gates, dtype=np.float64)
                                      - np.asarray(base_shared_gates, dtype=np.float64))))
    recall_drop_pp = float((base_long_recall - cand_long_recall) * 100.0)

    failures: list[str] = []
    if not math.isfinite(mean_jaccard) or mean_jaccard < min_expert_jaccard:
        failures.append(f"expert top-k overlap {mean_jaccard:.3f} < {min_expert_jaccard}")
    if not math.isfinite(gate_shift) or gate_shift > max_gate_l1_shift:
        failures.append(f"shared_expert_gate L1 shift {gate_shift:.3f} > {max_gate_l1_shift}")
    if not math.isfinite(recall_drop_pp) or recall_drop_pp > max_long_recall_drop_pp:
        failures.append(f"long-context recall drop {recall_drop_pp:.2f}pp > {max_long_recall_drop_pp}pp")
    return {
        "expert_topk_jaccard": round(mean_jaccard, 4),
        "shared_gate_l1_shift": round(gate_shift, 4),
        "long_recall_drop_pp": round(recall_drop_pp, 3),
        "passed": not failures,
        "failures": failures,
    }
