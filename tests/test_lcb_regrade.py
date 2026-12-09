"""Tests for the offline LiveCodeBench special-judge re-grader (`fn_adapter/lcb_regrade.py`)."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import random

import pytest

from fn_adapter.lcb_regrade import (
    abc396_e_reference,
    check_abc396_e,
    check_arc191_c,
    grade_with_special_judge,
    is_probable_prime,
    judge_self_check,
    main as regrade_main,
    multiplicative_order_is,
    prime_factors,
    regrade_eval_dir,
    scrub_paths,
)

# Real saved Phase 2 solutions (stratified40): T2's closed form and the promoted A_base_cegis table.
ARC_T2_FORMULA = (
    "import sys\n"
    "def main():\n"
    "    data = sys.stdin.buffer.read().split()\n"
    "    t = int(data[0])\n"
    "    ans = []\n"
    "    for i in range(1, t + 1):\n"
    "        n = int(data[i])\n"
    "        a = n + 1\n"
    "        m = n * n\n"
    "        ans.append(f\"{a} {m}\")\n"
    "    sys.stdout.write(\"\\n\".join(ans))\n"
    "if __name__ == \"__main__\":\n"
    "    main()\n"
)
ARC_CEGIS_TABLE = ARC_T2_FORMULA.replace(
    "        a = n + 1\n        m = n * n\n",
    "        special = {1: (20250126, 1), 3: (2, 7), 16: (11, 68), 55: (33, 662)}\n"
    "        if n in special:\n"
    "            a, m = special[n]\n"
    "        else:\n"
    "            a = n + 1\n"
    "            m = n * n\n",
)
# A "pure lookup" overfit that only knows the sample answers (fails every other N).
ARC_SAMPLE_ONLY = (
    "import sys\n"
    "data = sys.stdin.read().split()\n"
    "special = {1: (20250126, 1), 3: (2, 7), 16: (11, 68), 55: (33, 662)}\n"
    "print('\\n'.join('%d %d' % special.get(int(x), (2, 7)) for x in data[1:]))\n"
)

ARC_SAMPLE_IN = "4\n3\n16\n1\n55"
ARC_SAMPLE_OUT = "2 7\n11 68\n20250126 1\n33 662"
ARC_HARD_NS = [1, 2, 3, 4, 6, 7, 12, 16, 55, 64, 97, 360, 1024, 65536, 999983, 735134400, 999999937, 536870912, 10**9]


def _formula_out(ns):
    return "\n".join(f"{n + 1} {n * n}" for n in ns)


def _arc_item():
    priv_in = f"{len(ARC_HARD_NS)}\n" + "\n".join(map(str, ARC_HARD_NS)) + "\n"
    return {
        "task_id": "arc191_c",
        "public_test_cases": json.dumps([{"input": ARC_SAMPLE_IN, "output": ARC_SAMPLE_OUT, "testtype": "stdin"}]),
        "private_test_cases": json.dumps([{"input": priv_in, "output": _formula_out(ARC_HARD_NS), "testtype": "stdin"}]),
    }


# --------------------------------------------------------------------------------------------------
# arc191_c judge
# --------------------------------------------------------------------------------------------------

def _brute_order(a: int, m: int, limit: int = 200) -> int | None:
    for k in range(1, limit + 1):
        if (pow(a, k) - 1) % m == 0:
            return k
    return None


def test_multiplicative_order_matches_bruteforce_exhaustively():
    for m in range(1, 31):
        for a in range(1, 31):
            order = _brute_order(a, m)
            for n in range(1, 41):
                assert multiplicative_order_is(a, m, n) is (order == n), (a, m, n, order)


def test_prime_factors_matches_trial_division():
    def trial(n):
        out, d = set(), 2
        while d * d <= n:
            while n % d == 0:
                out.add(d)
                n //= d
            d += 1
        if n > 1:
            out.add(n)
        return tuple(sorted(out))

    rng = random.Random(7)
    samples = [1, 2, 3, 4, 97, 999983, 999999937, 999983 * 999979, 2**30, 3**18, 735134400, 10**9]
    samples += [rng.randrange(1, 10**9) for _ in range(300)]
    for n in samples:
        assert prime_factors(n) == trial(n), n
    assert is_probable_prime(999999937) and not is_probable_prime(999983 * 999979)


def test_arc191c_accepts_official_sample_and_alternative_valid_answers():
    assert check_arc191_c(ARC_SAMPLE_IN, ARC_SAMPLE_OUT) == (True, "")
    # (N+1, N^2) is valid for every N (order of 1+N mod N^2 is N); N=1 -> (2, 1) is valid too.
    assert check_arc191_c(ARC_SAMPLE_IN, "4 9\n17 256\n2 1\n56 3025")[0] is True
    ns_in = f"{len(ARC_HARD_NS)}\n" + "\n".join(map(str, ARC_HARD_NS))
    assert check_arc191_c(ns_in, _formula_out(ARC_HARD_NS))[0] is True
    # Official statement's alternative (100, 777) for N=3, and N=1 with any (A, 1).
    assert check_arc191_c("2\n3\n1", "100 777\n5 1")[0] is True
    # Boundary: M = 10^18 exactly is allowed.
    assert check_arc191_c("1\n1000000000", f"{10**9 + 1} {10**18}")[0] is True


@pytest.mark.parametrize(
    ("stdin", "stdout", "why"),
    [
        ("1\n3", "2 7 9", "expected 2 integers"),
        ("1\n3", "2", "expected 2 integers"),
        ("1\n4", "4 5", "divides N/2"),             # ord_5(4) = 2, not 4
        ("1\n6", "2 7", "divides N/2"),             # ord_7(2) = 3 divides 6/2
        ("1\n2", "5 1", "divides N/2"),             # M=1 gives minimal n = 1
        ("1\n3", "0 7", "outside [1, 10^18]"),
        ("1\n3", f"2 {10**18 + 1}", "outside [1, 10^18]"),
        ("1\n3", "02 7", "non-canonical"),
        ("1\n3", "-2 7", "non-canonical"),
        ("1\n5", "2 7", "A^N mod M != 1"),
    ],
)
def test_arc191c_rejects_invalid_answers(stdin, stdout, why):
    ok, msg = check_arc191_c(stdin, stdout)
    assert ok is False
    assert why in msg or (why == "divides N/2" and "divides N/" in msg), msg


def test_arc191c_real_solutions_formula_vs_hardcoded_table_vs_sample_only():
    item = _arc_item()
    assert judge_self_check(item, check_arc191_c)["rejected"] == []
    formula = grade_with_special_judge(item, ARC_T2_FORMULA, check_arc191_c)
    assert formula["passed"] and formula["passed_count"] == formula["total_count"] == 2
    # The hardcoded table only replaces sample cases with valid sample answers -> the special judge accepts
    # it (this is exactly why the separate anti-hardcoding audit is required).
    table = grade_with_special_judge(item, ARC_CEGIS_TABLE, check_arc191_c)
    assert table["passed"] is True
    sample_only = grade_with_special_judge(item, ARC_SAMPLE_ONLY, check_arc191_c)
    assert sample_only["passed"] is False and sample_only["pass_mask"] == [True, False]
    assert sample_only["first_error"].startswith("special_judge_reject on test 1")


def test_special_judge_runs_every_test_and_reports_runtime_failures():
    item = _arc_item()
    crash = grade_with_special_judge(item, "raise SystemExit(3)\n", check_arc191_c)
    assert crash["passed"] is False and crash["total_count"] == 2 and crash["passed_count"] == 0
    assert crash["first_error"].startswith("rc=3 on test 0")
    slow = grade_with_special_judge(item, "while True:\n    pass\n", check_arc191_c, timeout_s=0.5)
    assert slow["statuses"].get("timeout") == 2 and slow["first_error"] == "timeout on test 0"


# --------------------------------------------------------------------------------------------------
# abc396_e judge
# --------------------------------------------------------------------------------------------------

ABC_T2_CODE = (
    "import sys\n"
    "def main():\n"
    "    data = list(map(int, sys.stdin.buffer.read().split()))\n"
    "    N, M = data[0], data[1]\n"
    "    adj = [[] for _ in range(N)]\n"
    "    idx = 2\n"
    "    for _ in range(M):\n"
    "        x = data[idx] - 1; y = data[idx + 1] - 1; z = data[idx + 2]; idx += 3\n"
    "        adj[x].append((y, z)); adj[y].append((x, z))\n"
    "    B = 31\n"
    "    val = [-1] * N\n"
    "    ans = [0] * N\n"
    "    for s in range(N):\n"
    "        if val[s] != -1:\n"
    "            continue\n"
    "        val[s] = 0; q = [s]; head = 0; cnt = [0] * B\n"
    "        while head < len(q):\n"
    "            u = q[head]; head += 1; vu = val[u]\n"
    "            for k in range(B):\n"
    "                cnt[k] += (vu >> k) & 1\n"
    "            for v, z in adj[u]:\n"
    "                nv = vu ^ z\n"
    "                if val[v] == -1:\n"
    "                    val[v] = nv; q.append(v)\n"
    "                elif val[v] != nv:\n"
    "                    print(-1); return\n"
    "        size = len(q); c = 0\n"
    "        for k in range(B):\n"
    "            if cnt[k] > size - cnt[k]:\n"
    "                c |= 1 << k\n"
    "        for u in q:\n"
    "            ans[u] = val[u] ^ c\n"
    "    print(' '.join(map(str, ans)))\n"
    "main()\n"
)

ABC_CASE = "4 3\n4 4 0\n3 2 23\n4 1 22"  # real private test 4 of abc396_e


def test_abc396e_accepts_alternate_minimum_sum_solutions():
    assert check_abc396_e(ABC_CASE, "22 23 0 0") == (True, "")
    assert check_abc396_e(ABC_CASE, "0 0 23 22\n") == (True, "")
    assert check_abc396_e("3 2\n1 3 4\n1 2 3", "0 3 4")[0] is True
    assert check_abc396_e("3 3\n1 3 4\n1 2 3\n2 3 5", "-1")[0] is True
    assert check_abc396_e("5 8\n4 2 4\n2 3 11\n3 4 15\n4 5 6\n3 2 11\n3 3 0\n3 1 9\n3 4 15", "0 2 9 6 0")[0] is True


@pytest.mark.parametrize(
    ("stdin", "stdout", "why"),
    [
        (ABC_CASE, "22 23 0 1", "XOR constraint violated"),
        (ABC_CASE, "23 22 1 1", "sum 47 > minimum 45"),
        (ABC_CASE, "-1", "printed -1 for a feasible instance"),
        (ABC_CASE, "22 23 0", "expected 4 integers"),
        (ABC_CASE, "22 23 0 0 0", "expected 4 integers"),
        (ABC_CASE, "22 23 -0 0", "not a canonical"),
        ("3 3\n1 3 4\n1 2 3\n2 3 5", "0 3 4", "infeasible"),
        ("2 1\n1 1 5", "0 0", "infeasible"),  # self-loop with non-zero XOR is impossible
    ],
)
def test_abc396e_rejects_invalid_xor_nonminimal_and_format(stdin, stdout, why):
    ok, msg = check_abc396_e(stdin, stdout)
    assert ok is False and why in msg, msg


def test_abc396e_reference_minimum_matches_bruteforce():
    rng = random.Random(1234)
    for _ in range(150):
        n = rng.randint(1, 5)
        m = rng.randint(0, 6)
        edges = [(rng.randint(1, n), rng.randint(1, n), rng.randint(0, 7)) for _ in range(m)]
        stdin = f"{n} {m}\n" + "\n".join(f"{x} {y} {z}" for x, y, z in edges)
        best = None
        for seq in itertools.product(range(8), repeat=n):
            if all(seq[x - 1] ^ seq[y - 1] == z for x, y, z in edges):
                s = sum(seq)
                best = s if best is None or s < best else best
        _, _, _, feasible, opt = abc396_e_reference(stdin)
        assert feasible is (best is not None)
        if feasible:
            assert opt == best, (stdin, opt, best)


def test_abc396e_real_solution_passes_special_judge_on_alternate_answer_case():
    item = {
        "task_id": "abc396_e",
        "public_test_cases": json.dumps([
            {"input": "3 2\n1 3 4\n1 2 3", "output": "0 3 4", "testtype": "stdin"},
            {"input": "3 3\n1 3 4\n1 2 3\n2 3 5", "output": "-1", "testtype": "stdin"},
        ]),
        "private_test_cases": json.dumps([
            {"input": ABC_CASE, "output": "22 23 0 0\n", "testtype": "stdin"},
            # Star: root potential 0 gives sum 15; the optimum moves the 5 onto the root (sum 5).
            {"input": "4 3\n1 2 5\n1 3 5\n1 4 5", "output": "5 0 0 0", "testtype": "stdin"},
        ]),
    }
    assert judge_self_check(item, check_abc396_e)["official_outputs_accepted"] == 4
    rep = grade_with_special_judge(item, ABC_T2_CODE, check_abc396_e)
    assert rep["passed"] is True and rep["passed_count"] == 4
    bad = grade_with_special_judge(item, ABC_T2_CODE.replace("if cnt[k] > size - cnt[k]:", "if False:"), check_abc396_e)
    assert bad["passed"] is False and bad["pass_mask"] == [True, True, True, False]
    assert "sum 15 > minimum 5" in bad["first_error"]


# --------------------------------------------------------------------------------------------------
# End-to-end re-grade of a synthetic eval dir (read-only on JSONL, no LLM)
# --------------------------------------------------------------------------------------------------

def _write_dataset(path: Path) -> None:
    rows = [
        {
            "question_id": "arc191_c", "platform": "atcoder", "difficulty": "hard",
            "question_content": "Find one pair (A, M). If there are multiple valid solutions, any one of them is considered correct.",
            "starter_code": "", "metadata": "{}",
            **{k: v for k, v in _arc_item().items() if k != "task_id"},
        },
        {
            "question_id": "abc001_a", "platform": "atcoder", "difficulty": "easy",
            "question_content": "Print the sum.", "starter_code": "", "metadata": "{}",
            "public_test_cases": json.dumps([{"input": "1 2", "output": "3", "testtype": "stdin"}]),
            "private_test_cases": json.dumps([]),
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _write_eval_dir(d: Path) -> None:
    d.mkdir()
    ids = ["abc001_a", "arc191_c"]
    (d / "manifest__livecodebench.json").write_text(json.dumps({
        "suite": "livecodebench", "lcb_sample": "stratified40", "seed": 42, "n": 2,
        "item_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "runner_sha256": "x", "base_url": "http://127.0.0.1:1", "model": "qwen3.8-flash-next-iq3_s",
    }), encoding="utf-8")
    sum_code = "a, b = map(int, input().split())\nprint(a + b)\n"
    t3_code = ARC_T2_FORMULA.replace("        a = n + 1\n        m = n * n\n        ans.append(f\"{a} {m}\")", "        ans.append(f\"{n + 1} {n * n}\")")
    arms = {
        "T2": [("abc001_a", True, sum_code, 10), ("arc191_c", False, ARC_T2_FORMULA, 1486)],
        "T3_cd": [("abc001_a", True, sum_code, 11), ("arc191_c", False, t3_code, 4089)],
        "C_div": [("abc001_a", False, "print(0)\n", 12), ("arc191_c", False, ARC_T2_FORMULA, 2186)],
    }
    for arm, recs in arms.items():
        lines = [json.dumps({"i": i, "task_id": tid, "passed": ok, "code": code, "tokens": tok,
                             "error": "" if ok else "mismatch on test 0", "arm": arm})
                 for i, (tid, ok, code, tok) in enumerate(recs)]
        (d / f"livecodebench__{arm}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    apex = [
        {"i": 0, "task_id": "abc001_a", "passed": True, "code": sum_code, "chosen": "A_base",
         "selector_reason": "public_tie_retained_anchor", "scores": {"A_base": 1, "B_cd": 1, "C_div": 0},
         "candidate_audit": {"A_base": {"hidden_passed": True, "reused": True, "tokens": 10},
                             "B_cd": {"hidden_passed": True, "reused": True, "tokens": 11},
                             "C_div": {"hidden_passed": False, "reused": True, "tokens": 12}}},
        {"i": 1, "task_id": "arc191_c", "passed": False, "code": ARC_CEGIS_TABLE, "chosen": "A_base_cegis",
         "selector_reason": "strict_pareto_cegis_promoted",
         "error": "mismatch on test 1 (C:\\Users\\someone\\AppData\\Local\\Temp\\x.py)",
         "scores": {"A_base": 0, "B_cd": 0, "C_div": 0, "A_base_cegis": 1},
         "candidate_audit": {"A_base": {"hidden_passed": False, "reused": True, "tokens": 1486},
                             "B_cd": {"hidden_passed": False, "reused": True, "tokens": 4089},
                             "C_div": {"hidden_passed": False, "reused": True, "tokens": 2186},
                             "A_base_cegis": {"hidden_passed": False, "reused": False, "tokens": 9439}}},
    ]
    (d / "livecodebench__apex.jsonl").write_text("".join(json.dumps(r) + "\n" for r in apex), encoding="utf-8")


def _tree_digest(d: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def test_regrade_eval_dir_end_to_end(tmp_path: Path):
    ds = tmp_path / "test6.jsonl"
    _write_dataset(ds)
    ev = tmp_path / "gate2_fake"
    _write_eval_dir(ev)
    before = _tree_digest(ev)

    rep = regrade_eval_dir(ev, dataset_path=ds)
    assert _tree_digest(ev) == before  # original JSONL/manifest untouched

    assert rep["source"]["manifest_item_ids_verified"] is True
    assert rep["grading_policy"]["special_judge_tasks"] == ["arc191_c"]
    arms = rep["arms"]
    assert (arms["T2"]["raw_passed"], arms["T2"]["regraded_passed"], arms["T2"]["delta"]) == (1, 2, 1)
    assert (arms["T3_cd"]["raw_passed"], arms["T3_cd"]["regraded_passed"]) == (1, 2)
    assert (arms["C_div"]["raw_passed"], arms["C_div"]["regraded_passed"]) == (0, 1)
    assert arms["T2"]["flips"] == [{"task_id": "arc191_c", "raw": False, "regraded": True}]
    # APEX: hardcoded CEGIS passes the special judge but is flagged; gate counterfactual = anchor A_base.
    assert (arms["apex"]["raw_passed"], arms["apex"]["regraded_passed"]) == (1, 2)
    assert arms["apex"]["regraded_passed_with_anti_hardcoding_gate"] == 2
    audit = rep["anti_hardcoding_audit"]
    assert len(audit) == 1 and audit[0]["task_id"] == "arc191_c"
    assert audit[0]["anti_hardcoding"]["flagged"] is True
    assert audit[0]["anti_hardcoding"]["reason"] == "rejected_hardcoding_overfit"
    assert audit[0]["base_provenance"] == "reused_T2_record"
    assert audit[0]["gate_counterfactual"] == {"selected": "A_base", "reason": "public_tie_retained_anchor", "passed": True}
    cand = rep["apex_candidate_regrade"]["arc191_c"]
    assert cand["A_base"]["regraded_passed"] is True and cand["A_base_cegis"]["regraded_passed"] is True
    assert rep["multi_answer_statement_scan"]["uncovered_by_special_judge"] == []
    # No absolute local paths survive into the report.
    blob = json.dumps(rep)
    assert "C:\\\\Users" not in blob and str(tmp_path) not in blob and "<path>" in blob


def test_regrade_cli_writes_report(tmp_path: Path, capsys):
    ds = tmp_path / "test6.jsonl"
    _write_dataset(ds)
    ev = tmp_path / "gate2_fake"
    _write_eval_dir(ev)
    out = tmp_path / "out" / "report.json"
    assert regrade_main(["--dir", str(ev), "--dataset", str(ds), "--out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == "flotris.lcb_special_judge_regrade.v1"
    assert rep["arms"]["apex"]["delta"] == 1
    assert '"T2"' in capsys.readouterr().out


def test_regrade_detects_corrupted_task_order(tmp_path: Path):
    ds = tmp_path / "test6.jsonl"
    _write_dataset(ds)
    ev = tmp_path / "gate2_fake"
    _write_eval_dir(ev)
    p = ev / "livecodebench__T2.jsonl"
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    recs[0]["task_id"], recs[1]["task_id"] = recs[1]["task_id"], recs[0]["task_id"]
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task order differs"):
        regrade_eval_dir(ev, dataset_path=ds)


def test_scrub_paths_removes_windows_posix_and_unc_paths():
    s = scrub_paths({"a": ["File \"C:\\Users\\bob\\x.py\", line 3", "/home/bob/t.py", "\\\\srv\\share\\f"], "k": 1})
    assert s == {"a": ["File \"<path>\", line 3", "<path>", "<path>"], "k": 1}


def test_p2_1_canon_uint_huge_integer_output_fails_cleanly_without_crash():
    """Phase-A audit P2-1: >4300-digit outputs exceed `int_max_str_digits` -> clean failure, no ValueError."""
    import sys

    from fn_adapter.lcb_regrade import _canon_uint

    limit = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 4300
    huge = "9" * (max(limit, 4300) + 1)
    assert _canon_uint(huge) is None
    assert _canon_uint("123") == 123 and _canon_uint("0") == 0
    assert _canon_uint("007") is None and _canon_uint("-1") is None
    ok, msg = check_arc191_c("1 3", f"{huge} 7")
    assert ok is False and "non-canonical" in msg
    ok2, msg2 = check_abc396_e(ABC_CASE, f"{huge} 23 0 0")
    assert ok2 is False and "not a canonical" in msg2

