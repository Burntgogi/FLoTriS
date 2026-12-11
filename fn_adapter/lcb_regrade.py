"""Offline LiveCodeBench special-judge re-grader for saved FLoTriS benchmark JSONL records.

The upstream runner grades LiveCodeBench stdin problems by exact (token/float-tolerant) output match.
That is the official checker for single-answer problems, but some AtCoder problems accept *any* valid
answer. In the Phase 2 `stratified40` audit two such problems were found:

  * `arc191_c` (ARC191 C): print any `(A, M)` with `1 <= A, M <= 10^18` such that the multiplicative
    order of `A` modulo `M` is exactly `N`.
  * `abc396_e` (ABC396 E): print any XOR-consistent sequence with the minimum possible sum (or `-1`).

This module re-executes the *saved* solution code of every arm (no LLM calls, original JSONL files are
only read) against the real `test6.jsonl` public + private tests of those problems using exact special
judges, audits promoted CEGIS repairs with the anti-hardcoding gate, and writes a JSON report:

    python -m fn_adapter.lcb_regrade --dir <eval_dir> --out <report.json> [--dataset test6.jsonl]
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Callable, Mapping, Sequence

from ._fast_worker import run_in_worker
from .anti_hardcoding import check_cegis_hardcoding_overfit
from .upstream_bench_runner import (
    APEX_LOOPED_CANDIDATES,
    _decode_lcb_tests_checked,
    grade_livecodebench_report,
)

REPORT_SCHEMA = "flotris.lcb_special_judge_regrade.v1"
ARC191C_LIMIT = 10**18
_CANON_UINT_RE = re.compile(r"0|[1-9][0-9]*")

Checker = Callable[[str, str], tuple[bool, str]]


# --------------------------------------------------------------------------------------------------
# Number theory helpers (exact; deterministic Miller-Rabin + Pollard-Brent rho)
# --------------------------------------------------------------------------------------------------

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(n: int) -> bool:
    """Deterministic primality for n < 3.3e24 (covers every N <= 10^9 used here)."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n: int, seed: int) -> int:
    if n % 2 == 0:
        return 2
    rng = random.Random(seed)
    y, c, m = rng.randrange(1, n), rng.randrange(1, n), 128
    g = r = q = 1
    x = ys = y
    while g == 1:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        k = 0
        while k < r and g == 1:
            ys = y
            for _ in range(min(m, r - k)):
                y = (y * y + c) % n
                q = q * abs(x - y) % n
            g = math.gcd(q, n)
            k += m
        r *= 2
    if g == n:
        g = 1
        while g == 1:
            ys = (ys * ys + c) % n
            g = math.gcd(abs(x - ys), n)
    return g


@lru_cache(maxsize=65536)
def prime_factors(n: int) -> tuple[int, ...]:
    """Sorted distinct prime factors of `n >= 1` (empty for n == 1)."""
    if n < 1:
        raise ValueError("prime_factors requires n >= 1")
    out: set[int] = set()
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        for p in (2, 3, 5, 7, 11, 13):
            if m % p == 0:
                out.add(p)
                while m % p == 0:
                    m //= p
        if m == 1:
            continue
        if is_probable_prime(m):
            out.add(m)
            continue
        seed = 1
        d = m
        while d in (1, m):
            d = _pollard_brent(m, seed)
            seed += 1
        stack.extend((d, m // d))
    return tuple(sorted(out))


def multiplicative_order_is(a: int, m: int, n: int) -> bool:
    """True iff the smallest positive k with `m | a^k - 1` exists and equals `n`."""
    one = 1 % m
    if pow(a, n, m) != one:
        return False
    return all(pow(a, n // p, m) != one for p in prime_factors(n))


# --------------------------------------------------------------------------------------------------
# Special judges
# --------------------------------------------------------------------------------------------------

def _canon_uint(tok: str) -> int | None:
    """Canonical non-negative decimal integer, else None.

    `int()` raises `ValueError` for decimal strings above `sys.get_int_max_str_digits()` (4300 digits
    by default); such an output is far outside every judge's value range, so it is a clean judge
    failure (None) rather than a crash of the whole regrade.
    """
    if not _CANON_UINT_RE.fullmatch(tok):
        return None
    try:
        return int(tok)
    except ValueError:
        return None


def check_arc191_c(stdin: str, stdout: str) -> tuple[bool, str]:
    """Official ARC191 C rule for every test case: `1 <= A, M <= 10^18` and ord_M(A) == N exactly."""
    inp = stdin.split()
    if not inp:
        raise ValueError("arc191_c: empty input")
    t = int(inp[0])
    ns = [int(x) for x in inp[1:1 + t]]
    if len(ns) != t or any(not (1 <= n <= 10**9) for n in ns):
        raise ValueError("arc191_c: malformed judge input")
    toks = stdout.split()
    if len(toks) != 2 * t:
        return False, f"expected {2 * t} integers ({t} pairs), got {len(toks)} tokens"
    for i, n in enumerate(ns):
        a = _canon_uint(toks[2 * i])
        m = _canon_uint(toks[2 * i + 1])
        if a is None or m is None:
            return False, f"case {i + 1}: non-canonical integer tokens {toks[2 * i]!r} {toks[2 * i + 1]!r}"
        if not (1 <= a <= ARC191C_LIMIT and 1 <= m <= ARC191C_LIMIT):
            return False, f"case {i + 1} (N={n}): A={a}, M={m} outside [1, 10^18]"
        if pow(a, n, m) != 1 % m:
            return False, f"case {i + 1} (N={n}): A^N mod M != 1 for A={a}, M={m}"
        for p in prime_factors(n):
            if pow(a, n // p, m) == 1 % m:
                return False, f"case {i + 1} (N={n}): order of A={a} mod M={m} divides N/{p}"
    return True, ""


@lru_cache(maxsize=256)
def abc396_e_reference(stdin: str) -> tuple[int, int, tuple[tuple[int, int, int], ...], bool, int]:
    """Return `(N, M, edges, feasible, optimal_min_sum)` for an ABC396 E input (exact, bit-by-bit)."""
    vals = [int(x) for x in stdin.split()]
    if len(vals) < 2:
        raise ValueError("abc396_e: malformed judge input")
    n, m = vals[0], vals[1]
    if len(vals) != 2 + 3 * m or n < 1:
        raise ValueError("abc396_e: malformed judge input (edge count)")
    edges: list[tuple[int, int, int]] = []
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for i in range(m):
        x, y, z = vals[2 + 3 * i], vals[3 + 3 * i], vals[4 + 3 * i]
        if not (1 <= x <= n and 1 <= y <= n and z >= 0):
            raise ValueError("abc396_e: edge out of range")
        edges.append((x - 1, y - 1, z))
        adj[x - 1].append((y - 1, z))
        adj[y - 1].append((x - 1, z))
    pot = [-1] * n
    total = 0
    for s in range(n):
        if pot[s] != -1:
            continue
        pot[s] = 0
        comp = [s]
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v, z in adj[u]:
                want = pot[u] ^ z
                if pot[v] == -1:
                    pot[v] = want
                    comp.append(v)
                elif pot[v] != want:
                    return n, m, tuple(edges), False, -1
        # Each bit of a component is independent: flipping the root bit flips that bit everywhere.
        bits = max(pot[u] for u in comp).bit_length()
        size = len(comp)
        for b in range(bits):
            ones = sum((pot[u] >> b) & 1 for u in comp)
            total += min(ones, size - ones) << b
    return n, m, tuple(edges), True, total


def check_abc396_e(stdin: str, stdout: str) -> tuple[bool, str]:
    """Official ABC396 E rule: `-1` iff infeasible, else a good sequence with the exact minimum sum."""
    n, _m, edges, feasible, opt = abc396_e_reference(stdin)
    toks = stdout.split()
    if not feasible:
        return (toks == ["-1"], "" if toks == ["-1"] else f"instance infeasible; expected -1, got {len(toks)} tokens")
    if toks == ["-1"]:
        return False, "printed -1 for a feasible instance"
    if len(toks) != n:
        return False, f"expected {n} integers, got {len(toks)} tokens"
    seq: list[int] = []
    for i, tok in enumerate(toks):
        v = _canon_uint(tok)
        if v is None:
            return False, f"A_{i + 1}={tok!r} is not a canonical non-negative integer"
        seq.append(v)
    for x, y, z in edges:
        if seq[x] ^ seq[y] != z:
            return False, f"XOR constraint violated: A_{x + 1} ^ A_{y + 1} = {seq[x] ^ seq[y]} != {z}"
    s = sum(seq)
    if s < opt:
        raise RuntimeError(f"abc396_e judge inconsistency: valid sequence sum {s} < computed optimum {opt}")
    if s > opt:
        return False, f"good sequence but sum {s} > minimum {opt}"
    return True, ""


SPECIAL_JUDGES: dict[str, Checker] = {
    "arc191_c": check_arc191_c,
    "abc396_e": check_abc396_e,
}

_MULTI_ANSWER_RE = re.compile(
    r"(if there are multiple|any of them|any one of them|print any|multiple (valid |correct )?"
    r"(solutions|answers|sequences|pairs|outputs)|any (valid|correct) (answer|solution|output))",
    flags=re.IGNORECASE,
)


# --------------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------------

def _all_tests(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    pub, ok_pub = _decode_lcb_tests_checked(item.get("public_test_cases"))
    priv, ok_priv = _decode_lcb_tests_checked(item.get("private_test_cases"))
    if not ok_pub or not ok_priv:
        raise ValueError(f"test decode failed for {item.get('task_id')}")
    return list(pub) + list(priv)


def grade_with_special_judge(
    item: Mapping[str, Any],
    code: str,
    checker: Checker,
    *,
    timeout_s: float = 6.0,
) -> dict[str, Any]:
    """Run `code` on EVERY public+private stdin test and judge each output with `checker`."""
    tests = _all_tests(item)
    if not tests:
        return {"passed": False, "passed_count": 0, "total_count": 0, "pass_mask": [], "first_error": "no_test_cases", "statuses": {}}
    mask: list[bool] = []
    first_err = ""
    statuses: dict[str, int] = {}
    code_key = "sj_" + hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    with tempfile.TemporaryDirectory(prefix="lcb_sj_") as td:
        for idx, tc in enumerate(tests):
            if str(tc.get("testtype", "stdin")).lower() != "stdin":
                raise ValueError("special judges only support stdin tests")
            inp = str(tc.get("input", ""))
            res = run_in_worker(
                {"kind": "lcb_stdin", "cwd": td, "code": code, "code_key": code_key, "stdin": inp, "filename": "solution.py"},
                timeout_s=timeout_s,
            )
            status = str(res.get("status"))
            ok = False
            err = ""
            if status == "timeout":
                err = f"timeout on test {idx}"
            elif status != "done":
                err = f"{status} on test {idx} (rc={res.get('rc', -1)})"
            elif int(res.get("rc", 1)) != 0:
                err = f"rc={res.get('rc')} on test {idx}: {(res.get('stderr') or '')[-200:]}"
            else:
                ok, why = checker(inp, str(res.get("stdout") or ""))
                if not ok:
                    err = f"special_judge_reject on test {idx}: {why}"
            key = "accepted" if ok else (status if status != "done" else "rejected")
            statuses[key] = statuses.get(key, 0) + 1
            mask.append(ok)
            if not ok and not first_err:
                first_err = err
    return {
        "passed": all(mask),
        "passed_count": sum(mask),
        "total_count": len(mask),
        "pass_mask": mask,
        "first_error": first_err,
        "statuses": statuses,
    }


def judge_self_check(item: Mapping[str, Any], checker: Checker) -> dict[str, Any]:
    """Validate the judge: every official expected output must be accepted."""
    tests = _all_tests(item)
    rejected: list[dict[str, Any]] = []
    for idx, tc in enumerate(tests):
        ok, why = checker(str(tc.get("input", "")), str(tc.get("output", "")))
        if not ok:
            rejected.append({"index": idx, "why": why})
    return {"tests": len(tests), "official_outputs_accepted": len(tests) - len(rejected), "rejected": rejected}


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="strict").splitlines():
        if ln.strip():
            out.append(json.loads(ln))
    return out


def load_arm_records(eval_dir: Path, suite: str = "livecodebench") -> dict[str, list[dict[str, Any]]]:
    arms: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob(f"{suite}__*.jsonl")):
        arm = p.stem.split("__", 1)[1]
        recs = sorted(_read_jsonl(p), key=lambda r: int(r["i"]))
        idxs = [int(r["i"]) for r in recs]
        if len(set(idxs)) != len(idxs):
            raise ValueError(f"duplicate item index in {p.name}")
        arms[arm] = recs
    if not arms:
        raise FileNotFoundError(f"no {suite}__*.jsonl files in eval dir")
    return arms


def load_lcb_items(dataset_path: Path, task_ids: set[str]) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    with open(dataset_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row.get("question_id") or "")
            if tid in task_ids:
                items[tid] = {
                    "task_id": tid,
                    "platform": str(row.get("platform") or ""),
                    "difficulty": str(row.get("difficulty") or ""),
                    "question_content": str(row.get("question_content") or ""),
                    "starter_code": str(row.get("starter_code") or ""),
                    "public_test_cases": row.get("public_test_cases"),
                    "private_test_cases": row.get("private_test_cases"),
                    "metadata": row.get("metadata"),
                }
    missing = task_ids - set(items)
    if missing:
        raise ValueError(f"dataset is missing task ids: {sorted(missing)}")
    return items


def _default_dataset_path() -> Path:
    from huggingface_hub import hf_hub_download
    from .upstream_bench_runner import LCB_V6_PINNED_REVISION

    return Path(
        hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename="test6.jsonl",
            repo_type="dataset",
            revision=LCB_V6_PINNED_REVISION,
        )
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:[\\/][^\s'\"<>|,;]*"),
    re.compile(r"(?<![\w.])/(?:home|Users|tmp|root|content|var|mnt|private|opt|workspace)/[^\s'\"<>|,;]*"),
    re.compile(r"\\\\[^\s'\"<>|,;]+"),
)


def scrub_paths(obj: Any) -> Any:
    """Recursively replace absolute filesystem paths in strings with `<path>`."""
    if isinstance(obj, str):
        s = obj
        for pat in _PATH_PATTERNS:
            s = pat.sub("<path>", s)
        return s
    if isinstance(obj, list):
        return [scrub_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {scrub_paths(k) if isinstance(k, str) else k: scrub_paths(v) for k, v in obj.items()}
    return obj


# --------------------------------------------------------------------------------------------------
# Re-grade
# --------------------------------------------------------------------------------------------------

def _code_sha(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]


def _fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def _apex_candidate_sources(arm_by_task: Mapping[str, Mapping[str, dict[str, Any]]], rec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Recover each APEX candidate's code: chosen -> record code; reused -> matching arm record code."""
    tid = str(rec["task_id"])
    reuse_arm = {nm: arm for nm, arm, _seed in APEX_LOOPED_CANDIDATES}
    out: dict[str, dict[str, Any]] = {}
    audit = rec.get("candidate_audit") or {}
    for nm, entry in audit.items():
        if nm == rec.get("chosen"):
            out[nm] = {"code": str(rec.get("code") or ""), "provenance": "apex_record_chosen_code"}
            continue
        arm = reuse_arm.get(nm)
        src = (arm_by_task.get(arm) or {}).get(tid) if arm else None
        if entry.get("reused") and src is not None:
            tok_ok = int(src.get("tokens") or 0) == int(entry.get("tokens") or 0)
            if tok_ok and str(src.get("code") or "").strip():
                out[nm] = {"code": str(src["code"]), "provenance": f"reused_{arm}_record"}
                continue
            out[nm] = {"code": None, "provenance": f"reused_{arm}_record_token_mismatch"}
            continue
        out[nm] = {"code": None, "provenance": "code_not_saved"}
    # The chosen code may be a base candidate whose audit entry also exists (handled above).
    if rec.get("chosen") and rec["chosen"] not in out:
        out[str(rec["chosen"])] = {"code": str(rec.get("code") or ""), "provenance": "apex_record_chosen_code"}
    return out


def _gate_fallback_choice(
    rec: Mapping[str, Any],
    sources: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, str]:
    """Replay the runner's post-CEGIS selection with the CEGIS candidate rejected (no LLM needed unless
    >= 3 distinct codes tie, which would require edge-consensus generation)."""
    base_names = [nm for nm, _a, _s in APEX_LOOPED_CANDIDATES if nm in (rec.get("scores") or {})]
    scores = {nm: int(rec["scores"][nm]) for nm in base_names}
    if not scores:
        return None, "no_base_scores"
    top = max(scores.values())
    tied = [nm for nm in base_names if scores[nm] == top]
    codes: list[str] = []
    for nm in tied:
        code = (sources.get(nm) or {}).get("code")
        if code is None:
            return None, f"indeterminate_missing_code_{nm}"
        norm = code.strip()
        if norm not in codes:
            codes.append(norm)
    if len(codes) >= 3:
        return None, "indeterminate_requires_llm_edge_consensus"
    chosen = max(base_names, key=lambda nm: scores[nm])
    return chosen, "public_score_strict_win" if len(tied) == 1 else "public_tie_retained_anchor"


def regrade_eval_dir(
    eval_dir: Path,
    *,
    dataset_path: Path,
    suite: str = "livecodebench",
    timeout_s: float = 6.0,
    special_judges: Mapping[str, Checker] = SPECIAL_JUDGES,
    items: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    eval_dir = Path(eval_dir)
    arms = load_arm_records(eval_dir, suite)
    manifest_path = eval_dir / f"manifest__{suite}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None

    ref_arm = next(iter(arms.values()))
    ordered_ids = [str(r["task_id"]) for r in ref_arm]
    for arm, recs in arms.items():
        if [str(r["task_id"]) for r in recs] != ordered_ids:
            raise ValueError(f"arm {arm} task order differs from {next(iter(arms))}")
    ids_hash = hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest()
    manifest_ok = None if manifest is None else (manifest.get("item_ids_sha256") == ids_hash)

    if items is None:
        items = load_lcb_items(dataset_path, set(ordered_ids))
    arm_by_task = {arm: {str(r["task_id"]): r for r in recs} for arm, recs in arms.items()}

    sj_tasks = sorted(t for t in ordered_ids if t in special_judges)
    self_checks = {t: judge_self_check(items[t], special_judges[t]) for t in sj_tasks}
    for t, sc in self_checks.items():
        if sc["rejected"]:
            raise RuntimeError(f"special judge for {t} rejects official outputs: {sc['rejected'][:3]}")

    sj_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _sj(tid: str, code: str) -> dict[str, Any]:
        key = (tid, _code_sha(code))
        if key not in sj_cache:
            rep = grade_with_special_judge(items[tid], code, special_judges[tid], timeout_s=timeout_s)
            sj_cache[key] = {k: v for k, v in rep.items() if k != "pass_mask"}
        return sj_cache[key]

    per_arm: dict[str, dict[str, Any]] = {}
    per_item: dict[str, dict[str, Any]] = {t: {} for t in sj_tasks}
    for arm, recs in arms.items():
        raw = sum(1 for r in recs if r.get("passed") is True)
        regraded = 0
        flips: list[dict[str, Any]] = []
        for r in recs:
            tid = str(r["task_id"])
            raw_ok = r.get("passed") is True
            new_ok = raw_ok
            if tid in special_judges:
                code = str(r.get("code") or "")
                rep = _sj(tid, code) if code.strip() else {"passed": False, "passed_count": 0, "total_count": 0, "first_error": "no_code_saved", "statuses": {}}
                new_ok = bool(rep["passed"])
                entry = {
                    "raw_passed": raw_ok,
                    "raw_error": str(r.get("error") or "")[:240],
                    "regraded_passed": new_ok,
                    "sj_passed_count": rep["passed_count"],
                    "sj_total_count": rep["total_count"],
                    "sj_first_error": rep["first_error"][:240],
                    "sj_statuses": rep["statuses"],
                    "code_sha256_16": _code_sha(code),
                }
                if arm == "apex":
                    entry["chosen"] = r.get("chosen")
                    entry["selector_reason"] = r.get("selector_reason")
                per_item[tid][arm] = entry
                if new_ok != raw_ok:
                    flips.append({"task_id": tid, "raw": raw_ok, "regraded": new_ok})
            regraded += int(new_ok)
        per_arm[arm] = {
            "n": len(recs),
            "raw_passed": raw,
            "regraded_passed": regraded,
            "delta": regraded - raw,
            "raw_pass_rate": round(raw / max(1, len(recs)), 4),
            "regraded_pass_rate": round(regraded / max(1, len(recs)), 4),
            "flips": flips,
        }

    # ---- APEX candidate audit + anti-hardcoding audit of promoted CEGIS repairs --------------------
    apex_audit: list[dict[str, Any]] = []
    cand_regrade: dict[str, dict[str, Any]] = {}
    if "apex" in arms:
        adjusted = 0
        for r in arms["apex"]:
            tid = str(r["task_id"])
            sources = _apex_candidate_sources(arm_by_task, r)
            if tid in special_judges:
                cand_regrade[tid] = {}
                for nm, src in sources.items():
                    audit = (r.get("candidate_audit") or {}).get(nm, {})
                    row: dict[str, Any] = {"provenance": src["provenance"], "raw_hidden_passed": audit.get("hidden_passed")}
                    if src["code"] is not None:
                        rep = _sj(tid, src["code"])
                        row.update({"regraded_passed": rep["passed"], "sj_passed_count": rep["passed_count"], "sj_total_count": rep["total_count"]})
                    else:
                        row["regraded_passed"] = None
                    cand_regrade[tid][nm] = row

            chosen = str(r.get("chosen") or "")
            final_ok = per_item.get(tid, {}).get("apex", {}).get("regraded_passed", r.get("passed") is True)
            if chosen.endswith("_cegis"):
                base_nm = chosen[: -len("_cegis")]
                base_src = sources.get(base_nm) or {"code": None, "provenance": "missing"}
                item = items[tid]
                entry: dict[str, Any] = {
                    "task_id": tid,
                    "promoted_candidate": chosen,
                    "base_candidate": base_nm,
                    "base_provenance": base_src["provenance"],
                    "raw_passed": r.get("passed") is True,
                    "special_judge_task": tid in special_judges,
                }
                if base_src["code"] is None:
                    entry["anti_hardcoding"] = {"flagged": None, "reason": "base_code_unavailable"}
                    adjusted += int(final_ok)
                else:
                    pub_item = {**item, "private_test_cases": []}
                    base_rep = grade_livecodebench_report(pub_item, _fenced(base_src["code"]), timeout_s=timeout_s, stop_on_fail=False)
                    pub_tests, _ = _decode_lcb_tests_checked(item.get("public_test_cases"))
                    mask = list(base_rep["pass_mask"])
                    failing = [
                        {"input": str(tc.get("input", "")), "expected": str(tc.get("output", ""))}
                        for k, tc in enumerate(pub_tests) if k < len(mask) and not mask[k]
                    ]
                    verdict = check_cegis_hardcoding_overfit(
                        {"solution.py": base_src["code"]}, {"solution.py": str(r.get("code") or "")}, failing
                    )
                    entry["base_public_exact_match"] = f"{base_rep['passed_count']}/{base_rep['total_count']}"
                    entry["anti_hardcoding"] = verdict.to_dict()
                    entry["promoted_passes_special_judge"] = final_ok if tid in special_judges else None
                    if verdict.flagged:
                        fb_nm, fb_reason = _gate_fallback_choice(r, sources)
                        fb_ok: bool | None = None
                        if fb_nm is not None:
                            fb_code = (sources.get(fb_nm) or {}).get("code")
                            if tid in special_judges and fb_code is not None:
                                fb_ok = bool(_sj(tid, fb_code)["passed"])
                            else:
                                fb_ok = bool(((r.get("candidate_audit") or {}).get(fb_nm) or {}).get("hidden_passed"))
                        entry["gate_counterfactual"] = {"selected": fb_nm, "reason": fb_reason, "passed": fb_ok}
                        adjusted += int(bool(fb_ok))
                    else:
                        adjusted += int(final_ok)
                apex_audit.append(entry)
            else:
                adjusted += int(final_ok)
        per_arm["apex"]["regraded_passed_with_anti_hardcoding_gate"] = adjusted
        per_arm["apex"]["delta_with_anti_hardcoding_gate"] = adjusted - per_arm["apex"]["raw_passed"]

    multi_scan = []
    for tid in ordered_ids:
        q = str(items[tid].get("question_content") or "")
        if _MULTI_ANSWER_RE.search(q):
            multi_scan.append({"task_id": tid, "special_judge": tid in special_judges})

    report = {
        "schema": REPORT_SCHEMA,
        "suite": suite,
        "source": {
            "eval_dir_name": eval_dir.name,
            "dataset": "livecodebench/code_generation_lite:test6.jsonl",
            "dataset_sha256": _sha256_file(dataset_path) if dataset_path and Path(dataset_path).exists() else None,
            "manifest": {k: manifest.get(k) for k in ("lcb_sample", "seed", "n", "item_ids_sha256", "runner_sha256", "model")} if manifest else None,
            "item_ids_sha256_recomputed": ids_hash,
            "manifest_item_ids_verified": manifest_ok,
            "original_jsonl_modified": False,
        },
        "grading_policy": {
            "special_judge_tasks": sj_tasks,
            "special_judge_scope": "all public + private tests executed (no early stop), timeout_s per test",
            "timeout_s": timeout_s,
            "non_special_judge_tasks": "recorded verdict retained (exact-match grading is the official checker for single-answer problems)",
        },
        "judge_self_check": self_checks,
        "arms": per_arm,
        "special_judge_items": per_item,
        "apex_candidate_regrade": cand_regrade,
        "anti_hardcoding_audit": apex_audit,
        "multi_answer_statement_scan": {
            "flagged": multi_scan,
            "uncovered_by_special_judge": [x["task_id"] for x in multi_scan if not x["special_judge"]],
        },
    }
    return scrub_paths(report)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline LiveCodeBench special-judge re-grader (no LLM calls, read-only)")
    ap.add_argument("--dir", type=Path, required=True, help="Eval dir containing livecodebench__<arm>.jsonl + manifest")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--dataset", type=Path, default=None, help="Local test6.jsonl (default: HF hub cache download)")
    ap.add_argument("--suite", default="livecodebench")
    ap.add_argument("--timeout", type=float, default=6.0, help="Per-test timeout (same as the original grader)")
    args = ap.parse_args(argv)

    dataset = args.dataset or _default_dataset_path()
    report = regrade_eval_dir(args.dir, dataset_path=dataset, suite=args.suite, timeout_s=args.timeout)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    summary = {arm: {k: v for k, v in d.items() if k != "flips"} for arm, d in report["arms"].items()}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
