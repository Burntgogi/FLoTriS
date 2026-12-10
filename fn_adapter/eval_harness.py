"""Paired A/B evaluator, bootstrap CI / McNemar statistics, and Kill-Gate judge.

Enforces fixed denominator evaluation:
  - Identical task IDs & seeds for base vs adapted
  - Pass@1 paired win/loss breakdown + paired bootstrap 95% CI + exact McNemar p-value
  - Cost per attempt & cost per solved task (all attempts, not just solved subset)
  - Paired intersection tool-call and latency reduction (tasks solved by BOTH)
  - Non-degradation guardrails (base-code drift, decode tok/s, MTP acceptance, premature stop)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple



class _LazyNumpy:
    """Import numpy on first use: the statistics helpers need it, but importing this module (e.g. via
    `apex_engine` -> `hikari_option_a_live`) must work in a core install without numpy."""

    def __getattr__(self, name: str):
        try:
            import numpy
        except ImportError as exc:  # pragma: no cover - exercised only without numpy
            raise ImportError(
                "numpy is required for fn_adapter.eval_harness statistics; install `flotris[dev]` or `numpy`"
            ) from exc
        return getattr(numpy, name)


np = _LazyNumpy()


@dataclasses.dataclass
class TaskResult:
    task_id: str
    passed: bool
    tool_calls: int
    output_tokens: int
    wall_seconds: float
    premature_stop: Optional[bool] = None
    decode_tok_s: Optional[float] = None
    mtp_acceptance: Optional[float] = None
    seed: Optional[int] = None
    suite: str = "agent"
    family: Optional[str] = None
    stratum: Optional[str] = None


@dataclasses.dataclass
class KillGateThresholds:
    min_pass_delta_pp: float = 0.0           # hard non-degradation on pass@1
    target_min_gain_pct: float = 5.0
    target_stretch_gain_pct: float = 10.0
    min_tool_call_reduction_pct: float = 10.0
    max_tok_s_loss_pct: float = 5.0
    min_mtp_acceptance_ratio: float = 0.90
    max_base_code_drift_pp: float = 0.5
    max_premature_stop_increase_pp: float = 2.0


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial test on discordant pairs (wins vs losses)."""
    if wins < 0 or losses < 0:
        raise ValueError(f"wins and losses must be non-negative, got ({wins}, {losses})")
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)
    else:
        log2 = math.log(2.0)
        lg_n = math.lgamma(n + 1)
        tail = sum(math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.concatenate([arr[idx].mean(axis=1) for idx in _bootstrap_indices(rng, len(arr), n_boot)])
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def _bootstrap_indices(rng, n, draws=5000):
    batch_size = max(1, min(128, 1_000_000 // n))
    for start in range(0, draws, batch_size):
        yield rng.integers(n, size=(min(batch_size, draws - start), n))


def family_clustered_relative_ci(records, *, cluster_key="family", n_boot=5000, seed=42):
    """Paired records have base/cand outcomes, cluster ID, optional task_id, seed and stratum.

    Average seeds within task, then tasks within family. Each family has equal fixed
    weight. Draw the original number of families independently within each stratum.
    Returned gains and bounds are fractions (0.05 means a five percent relative gain).
    """
    if n_boot < 2:
        raise ValueError("n_boot must be at least two")
    families = {}
    strata = {}
    for i, row in enumerate(records):
        family = row[cluster_key]
        stratum = row.get("stratum")
        if strata.setdefault(family, stratum) != stratum:
            raise ValueError("a family cannot span strata")
        pair = np.asarray([row["base"], row["cand"]], dtype=float)
        if pair.shape != (2,) or not np.all((0 <= pair) & (pair <= 1)):
            raise ValueError("paired outcomes must be in [0, 1]")
        tasks = families.setdefault(family, {})
        tasks.setdefault(row.get("task_id", i), []).append(pair)

    groups = {}
    for family in sorted(families, key=repr):
        tasks = families[family]
        pair = np.mean([np.mean(rows, axis=0) for rows in tasks.values()], axis=0)
        groups.setdefault(strata[family], []).append(pair)
    result = {"status": "INCONCLUSIVE", "n_families": len(families), "relative_gain": None,
              "lower95": None, "ci90": None}
    if not families:
        return result
    totals = np.vstack([np.asarray(pairs) for pairs in groups.values()]).sum(axis=0)
    if totals[0] == 0:
        return result
    result["relative_gain"] = float(totals[1] / totals[0] - 1)
    rng = np.random.default_rng(seed)
    draws = np.zeros((n_boot, 2))
    for pairs in groups.values():
        arr = np.asarray(pairs)
        start = 0
        for idx in _bootstrap_indices(rng, len(arr), n_boot):
            draws[start:start + len(idx)] += arr[idx].sum(axis=1)
            start += len(idx)
    # Keep zero-denominator draws in the tails. A 0/0 draw can take either bound.
    valid = draws[:, 0] > 0
    gains = np.divide(draws[:, 1], draws[:, 0], out=np.full(n_boot, np.inf), where=valid) - 1
    if not np.any(valid) or np.allclose(gains[valid], gains[valid][0], rtol=1e-13, atol=1e-15):
        return result
    lower_draws = np.where(~valid & (draws[:, 1] == 0), -np.inf, gains)
    lo = float(np.quantile(lower_draws, 0.05, method="inverted_cdf"))
    hi = float(np.quantile(gains, 0.95, method="inverted_cdf"))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return result
    return {**result, "status": "OK", "lower95": lo, "ci90": [lo, hi]}


def _one_sided_bounds(base, adapted, *, relative=False):
    # An all-tied sample gives a degenerate bootstrap interval. Bound an unseen
    # discordance with the zero-count binomial upper limit in either direction.
    if np.array_equal(base, adapted):
        alpha = 0.025 if relative else 0.05
        bound = -100.0 * math.expm1(math.log(alpha) / len(base))
        if relative:
            # Allow for uncertainty in the baseline denominator as well.
            p = float(base.mean())
            z = 1.959963984540054
            m = len(base)
            lower_p = (p + z * z / (2 * m) - z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)))
            lower_p /= 1 + z * z / m
            if lower_p <= 0:
                return None, None
            bound /= lower_p
        return -bound, bound
    rng = np.random.default_rng(42)
    samples = []
    for idx in _bootstrap_indices(rng, len(base)):
        diff = 100.0 * (adapted[idx] - base[idx]).mean(axis=1)
        if relative:
            denom = base[idx].mean(axis=1)
            diff = np.divide(diff, denom, out=np.full_like(diff, -np.inf), where=denom > 0)
        samples.append(diff)
    bounds = np.quantile(np.concatenate(samples), [0.05, 0.95], method="inverted_cdf")
    return tuple(float(bound) if math.isfinite(bound) else None for bound in bounds)


def _paired_metric(base, adapted, ids, name, *, min_value, max_value=math.inf, ratio=True):
    baseline = [getattr(base[i], name) for i in ids]
    treatment = [getattr(adapted[i], name) for i in ids]
    if any(v is None or not math.isfinite(v) or not min_value <= v <= max_value
           for v in baseline + treatment):
        return None
    if not ratio:
        return 100.0 * (float(np.mean(treatment)) - float(np.mean(baseline)))
    baseline_mean = float(np.mean(baseline))
    return float(np.mean(treatment)) / baseline_mean if baseline_mean > 0 else None


def evaluate_paired_ab(
    base_results: Sequence[TaskResult],
    adapted_results: Sequence[TaskResult],
    *,
    base_code_drift_pp: Optional[float] = None,
    thresholds: Optional[KillGateThresholds] = None,
) -> Dict[str, object]:
    """Compute full paired A/B report and automated Kill Gate decision."""
    th = thresholds or KillGateThresholds()
    def pair_key(r):
        # Legacy inputs retain their unique-task contract. Family-tagged tasks can repeat across seeds.
        return (r.task_id, r.seed) if r.family is not None else (r.task_id,)

    base_map = {pair_key(r): r for r in base_results}
    adap_map = {pair_key(r): r for r in adapted_results}
    if len(base_map) != len(base_results) or len(adap_map) != len(adapted_results):
        raise ValueError("duplicate task_ids in paired results")
    if base_map.keys() != adap_map.keys():
        raise ValueError("task_ids differ between base and adapted results")
    suites = {"agent": [], "general": [], "long_context": []}
    for key in sorted(base_map, key=repr):
        b, a = base_map[key], adap_map[key]
        if b.suite not in suites or b.suite != a.suite or b.seed != a.seed:
            raise ValueError(f"invalid suite or mismatched suite/seed for {key}")
        if b.family != a.family or b.stratum != a.stratum:
            raise ValueError(f"mismatched family/stratum for {key}")
        suites[b.suite].append(key)
    common_ids = suites["agent"]
    if not common_ids:
        raise ValueError("no agent task_ids in paired results")

    n = len(common_ids)
    b_pass = np.array([1.0 if base_map[i].passed else 0.0 for i in common_ids])
    a_pass = np.array([1.0 if adap_map[i].passed else 0.0 for i in common_ids])
    pass_diffs = (a_pass - b_pass) * 100.0

    wins = int(np.sum((a_pass == 1.0) & (b_pass == 0.0)))
    losses = int(np.sum((a_pass == 0.0) & (b_pass == 1.0)))
    both_pass_ids = [i for i in common_ids if base_map[i].passed and adap_map[i].passed]

    base_pass_pct = float(b_pass.mean() * 100.0)
    adap_pass_pct = float(a_pass.mean() * 100.0)
    pass_delta_pp = adap_pass_pct - base_pass_pct
    ci_lo, ci_hi = paired_bootstrap_ci(pass_diffs)
    p_val = exact_mcnemar_p(wins, losses)

    # All-attempt tool calls & cost per solved task
    b_calls_all = float(np.mean([base_map[i].tool_calls for i in common_ids]))
    a_calls_all = float(np.mean([adap_map[i].tool_calls for i in common_ids]))
    tool_reduction_all_pct = (1.0 - a_calls_all / b_calls_all) * 100.0 if b_calls_all else None

    b_toks_per_solved = float(sum(base_map[i].output_tokens for i in common_ids)) / max(int(b_pass.sum()), 1)
    a_toks_per_solved = float(sum(adap_map[i].output_tokens for i in common_ids)) / max(int(a_pass.sum()), 1)

    # Paired intersection tool-call & wall-time change
    if both_pass_ids:
        b_calls_int = float(np.median([base_map[i].tool_calls for i in both_pass_ids]))
        a_calls_int = float(np.median([adap_map[i].tool_calls for i in both_pass_ids]))
        tool_reduction_int_pct = (1.0 - a_calls_int / b_calls_int) * 100.0 if b_calls_int else None
        b_sec_int = float(np.median([base_map[i].wall_seconds for i in both_pass_ids]))
        a_sec_int = float(np.median([adap_map[i].wall_seconds for i in both_pass_ids]))
    else:
        tool_reduction_int_pct = None
        b_sec_int, a_sec_int = 0.0, 0.0

    # Premature stop rate
    prem_delta_pp = _paired_metric(base_map, adap_map, common_ids, "premature_stop",
                                  min_value=0, max_value=1, ratio=False)
    speed_ratio = _paired_metric(base_map, adap_map, common_ids, "decode_tok_s", min_value=0)
    tok_s_loss_pct = None if speed_ratio is None else (1.0 - speed_ratio) * 100.0
    mtp_ratio = _paired_metric(base_map, adap_map, common_ids, "mtp_acceptance", min_value=0, max_value=1)
    relative_gain = 100.0 * (wins - losses) / int(b_pass.sum()) if b_pass.any() else None
    clustered = None
    if any(base_map[i].family is not None for i in common_ids):
        if any(base_map[i].family is None for i in common_ids):
            raise ValueError("all agent records need a family for clustered evaluation")
        clustered = family_clustered_relative_ci([
            {"family": base_map[i].family, "stratum": base_map[i].stratum, "task_id": base_map[i].task_id,
             "base": base_map[i].passed, "cand": adap_map[i].passed} for i in common_ids
        ])
        relative_gain = clustered["relative_gain"]
        if relative_gain is not None:
            relative_gain *= 100
        if clustered["ci90"] is None:
            gain_lo = gain_hi = None
        else:
            gain_lo, gain_hi = [100 * x for x in clustered["ci90"]]
    else:
        gain_lo, gain_hi = _one_sided_bounds(b_pass, a_pass, relative=True)

    # Kill Gate checks
    failures: List[str] = []
    missing: List[str] = []
    if clustered and clustered["status"] == "INCONCLUSIVE":
        missing.append("family-clustered relative gain unproven")
    if any(result.seed is None for result in base_results):
        missing.append("paired seeds")
    if pass_delta_pp < th.min_pass_delta_pp:
        failures.append(f"pass@1 degraded ({pass_delta_pp:+.2f}pp < {th.min_pass_delta_pp:+.2f}pp)")
    guardrails = {}
    for suite, minimum in {"general": -0.5, "long_context": -1.0}.items():
        ids = suites[suite]
        if not ids:
            missing.append(f"{suite} suite")
            continue
        b = np.asarray([base_map[i].passed for i in ids], dtype=float)
        a = np.asarray([adap_map[i].passed for i in ids], dtype=float)
        low, high = _one_sided_bounds(b, a)
        guardrails[suite] = {"n": len(ids), "delta_pp": 100.0 * float((a - b).mean()),
                             "lower95_pp": low, "upper95_pp": high}
        if low is None or high is None:
            missing.append(f"{suite} non-degradation unproven")
        elif low < minimum:
            if high < minimum:
                failures.append(f"{suite} regression ({high:+.2f}pp < {minimum:+.2f}pp)")
            else:
                missing.append(f"{suite} non-degradation unproven")

    for name, value, limit, sign in (
        ("base-code drift", base_code_drift_pp, th.max_base_code_drift_pp, 1),
        ("decode tok/s loss", tok_s_loss_pct, th.max_tok_s_loss_pct, 1),
        ("MTP acceptance ratio", mtp_ratio, th.min_mtp_acceptance_ratio, -1),
        ("premature stop increase", prem_delta_pp, th.max_premature_stop_increase_pp, 1),
    ):
        if value is None or not math.isfinite(value):
            missing.append(name)
        elif sign * value > sign * limit:
            failures.append(f"{name} violates threshold ({value:.4g}, limit {limit:.4g})")

    goal_tier = "INCONCLUSIVE"
    if failures:
        goal_tier = "FAILED_GUARDRAILS"
    elif not missing:
        if gain_lo is not None and gain_lo >= th.target_stretch_gain_pct:
            goal_tier = "STRETCH_GOAL_10PCT_MET"
        elif gain_lo is not None and gain_lo >= th.target_min_gain_pct:
            goal_tier = "MIN_GOAL_5PCT_MET"
        elif gain_hi is not None and gain_hi < th.target_min_gain_pct:
            goal_tier = "BELOW_MIN"
    gate_passed = goal_tier in {"STRETCH_GOAL_10PCT_MET", "MIN_GOAL_5PCT_MET"}

    def rounded(value, digits=2):
        return round(value, digits) if value is not None and math.isfinite(value) else None

    return {
        "n_tasks": n,
        **({"family_clustered": clustered} if clustered is not None else {}),
        "base_pass_pct": round(base_pass_pct, 2),
        "adapted_pass_pct": round(adap_pass_pct, 2),
        "pass_delta_pp": round(pass_delta_pp, 2),
        "pass_delta_ci95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "relative_gain_pct": rounded(relative_gain),
        "relative_gain_lower95_pct": rounded(gain_lo),
        "relative_gain_upper95_pct": rounded(gain_hi),
        "suite_guardrails": guardrails,
        "discordant_wins": wins,
        "discordant_losses": losses,
        "mcnemar_p": round(p_val, 5),
        "tool_calls_all_base": round(b_calls_all, 2),
        "tool_calls_all_adapted": round(a_calls_all, 2),
        "tool_reduction_all_pct": rounded(tool_reduction_all_pct),
        "tool_reduction_intersection_pct": rounded(tool_reduction_int_pct),
        "efficiency_target_met": tool_reduction_all_pct is not None and tool_reduction_all_pct >= th.min_tool_call_reduction_pct,
        "intersection_count": len(both_pass_ids),
        "intersection_median_sec": [round(b_sec_int, 2), round(a_sec_int, 2)],
        "tokens_per_solved": [round(b_toks_per_solved, 1), round(a_toks_per_solved, 1)],
        "premature_stop_delta_pp": rounded(prem_delta_pp),
        "decode_tok_s_loss_pct": rounded(tok_s_loss_pct),
        "mtp_acceptance_ratio": rounded(mtp_ratio, 4),
        "base_code_drift_pp": rounded(base_code_drift_pp),
        "gate_passed": gate_passed,
        "goal_tier": goal_tier,
        "failures": failures,
        "missing_or_unproven": missing,
    }
