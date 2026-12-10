"""Tests for the AST anti-hardcoding CEGIS gate (`fn_adapter/anti_hardcoding.py`) and its wiring."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from fn_adapter.anti_hardcoding import (
    REJECT_REASON,
    check_cegis_hardcoding_overfit,
    extract_test_literals,
    is_trivial_literal,
)
from fn_adapter.cross_verify_plugin import (
    TestOutcome,
    evaluate_pareto_cegis_acceptance,
    evaluate_pareto_cegis_acceptance_guarded,
)

# --------------------------------------------------------------------------------------------------
# The EXACT Phase 2 stratified40 `arc191_c` T2 (A_base) code and its promoted `A_base_cegis` repair.
# --------------------------------------------------------------------------------------------------

ARC191C_T2_CODE = '''import sys

def main():
    data = sys.stdin.buffer.read().split()
    if not data:
        return

    t = int(data[0])
    ans = []

    for i in range(1, t + 1):
        n = int(data[i])
        a = n + 1
        m = n * n
        ans.append(f"{a} {m}")

    sys.stdout.write("\\n".join(ans))

if __name__ == "__main__":
    main()
'''

ARC191C_A_BASE_CEGIS_CODE = '''import sys

def main():
    data = sys.stdin.buffer.read().split()
    if not data:
        return

    t = int(data[0])
    ans = []

    special = {
        1: (20250126, 1),
        3: (2, 7),
        16: (11, 68),
        55: (33, 662),
    }

    for i in range(1, t + 1):
        n = int(data[i])

        if n in special:
            a, m = special[n]
        else:
            a = n + 1
            m = n * n

        ans.append(f"{a} {m}")

    sys.stdout.write("\\n".join(ans))

if __name__ == "__main__":
    main()
'''

ARC191C_PUBLIC_FAIL = {"input": "4\n3\n16\n1\n55", "expected": "2 7\n11 68\n20250126 1\n33 662"}


def _check(before: str, after: str, failing, path: str = "solution.py", language: str = "python"):
    return check_cegis_hardcoding_overfit({path: before}, {path: after}, failing, language=language)


def test_exact_arc191c_a_base_cegis_patch_is_blocked():
    v = _check(ARC191C_T2_CODE, ARC191C_A_BASE_CEGIS_CODE, [ARC191C_PUBLIC_FAIL])
    assert v.flagged is True
    assert v.reason == REJECT_REASON == "rejected_hardcoding_overfit"
    assert [f.kind for f in v.findings] == ["lookup_table"]
    matched = set(v.findings[0].matched_literals)
    assert {"3", "16", "55", "7", "11", "68", "33", "662"} <= matched
    assert v.files_checked == ("solution.py",)
    assert dict(v.analyzers) == {"solution.py": "python_ast"}
    d = v.to_dict()
    assert json.loads(json.dumps(d)) == d  # JSON-serialisable telemetry


def test_arc191c_table_blocked_with_pytest_source_and_traceback_only_counterexamples():
    # Same patch, counterexample supplied as a pytest function + traceback (repo-APEX style).
    outcome = TestOutcome(
        name="spec__test_samples",
        passed=False,
        traceback_excerpt="E       assert (56, 3025) == (33, 662)",
        test_source=(
            "from sol import solve\n"
            "def test_samples():\n"
            "    assert solve(3) == (2, 7)\n"
            "    assert solve(16) == (11, 68)\n"
            "    assert solve(55) == (33, 662)\n"
        ),
    )
    before = "def solve(n):\n    return n + 1, n * n\n"
    after = (
        "SPECIAL = {3: (2, 7), 16: (11, 68), 55: (33, 662)}\n"
        "def solve(n):\n"
        "    if n in SPECIAL:\n"
        "        return SPECIAL[n]\n"
        "    return n + 1, n * n\n"
    )
    v = check_cegis_hardcoding_overfit({"src/sol.py": before}, {"src/sol.py": after}, [outcome])
    assert v.flagged and v.findings[0].kind == "lookup_table"
    lits = extract_test_literals([outcome])
    assert lits.has(("num", 55), "input") and lits.has(("num", 662), "expected")


def test_literal_equality_branch_chain_is_blocked():
    after = ARC191C_T2_CODE.replace(
        "        a = n + 1\n        m = n * n\n",
        "        if n == 3:\n            a, m = 2, 7\n"
        "        elif n == 16:\n            a, m = 11, 68\n"
        "        elif n == 55:\n            a, m = 33, 662\n"
        "        else:\n            a = n + 1\n            m = n * n\n",
    )
    v = _check(ARC191C_T2_CODE, after, [ARC191C_PUBLIC_FAIL])
    assert v.flagged and "literal_equality_branches" in {f.kind for f in v.findings}


def test_match_case_hardcoding_is_blocked():
    before = "def solve(n):\n    return n + 1, n * n\n"
    after = (
        "def solve(n):\n"
        "    match n:\n"
        "        case 3:\n            return 2, 7\n"
        "        case 16:\n            return 11, 68\n"
        "        case 55:\n            return 33, 662\n"
        "        case _:\n            return n + 1, n * n\n"
    )
    v = _check(before, after, ["def test_s():\n    assert solve(3) == (2, 7)\n    assert solve(16) == (11, 68)\n    assert solve(55) == (33, 662)\n"])
    assert v.flagged and v.findings[0].kind == "literal_equality_branches"


def test_single_branch_emitting_magic_expected_literal_is_blocked():
    before = "def solve(n):\n    return n + 1, n * n\n"
    after = "def solve(n):\n    if n == 1:\n        return 20250126, 1\n    return n + 1, n * n\n"
    v = _check(before, after, [{"input": "1", "expected": "20250126 1"}])
    assert v.flagged and v.findings[0].kind == "branch_emits_expected_literal"


def test_embedded_expected_stdout_string_is_blocked():
    after = 'import sys\nprint("2 7\\n11 68\\n20250126 1\\n33 662")\n'
    v = _check("import sys\nprint(0)\n", after, [ARC191C_PUBLIC_FAIL])
    assert v.flagged and v.findings[0].kind == "embedded_expected_output"


def test_js_object_lookup_table_and_switch_are_blocked():
    before = "function solve(n) {\n  return [n + 1, n * n];\n}\nmodule.exports = { solve };\n"
    after_obj = (
        "const SPECIAL = { 3: [2, 7], 16: [11, 68], 55: [33, 662] }; // memo\n"
        "function solve(n) {\n  if (n in SPECIAL) return SPECIAL[n];\n  return [n + 1, n * n];\n}\n"
        "module.exports = { solve };\n"
    )
    failing = [{"test_source": "test('s', () => { expect(solve(3)).toEqual([2, 7]); expect(solve(16)).toEqual([11, 68]); expect(solve(55)).toEqual([33, 662]); });",
                "input": "3\n16\n55", "expected": "2 7\n11 68\n33 662"}]
    v = _check(before, after_obj, failing, path="src/solve.js")
    assert v.flagged and v.findings[0].kind == "lookup_table"
    assert dict(v.analyzers)["src/solve.js"] == "js_tokens"

    after_switch = (
        "function solve(n) {\n  switch (n) {\n    case 3: return [2, 7];\n    case 16: return [11, 68];\n"
        "    case 55: return [33, 662];\n    default: return [n + 1, n * n];\n  }\n}\nmodule.exports = { solve };\n"
    )
    v2 = _check(before, after_switch, failing, path="src/solve.ts")
    assert v2.flagged and v2.findings[0].kind == "literal_equality_branches"


def test_js_equality_if_chain_with_strict_equals_is_blocked():
    before = "export function f(x: number): number {\n  return x * 2;\n}\n"
    after = (
        "export function f(x: number): number {\n"
        "  if (x === 17) { return 4913; }\n"
        "  if (x === 23) { return 12167; }\n"
        "  return x * 2;\n}\n"
    )
    v = _check(before, after, [{"input": "17\n23", "expected": "4913\n12167"}], path="lib/f.ts")
    assert v.flagged


# --------------------------------------------------------------------------------------------------
# Zero false positives on genuine algorithmic / boundary repairs
# --------------------------------------------------------------------------------------------------

def test_genuine_off_by_one_comparison_fix_not_flagged():
    before = "def count_le(xs, k):\n    return sum(1 for x in xs if x < k)\n"
    after = "def count_le(xs, k):\n    return sum(1 for x in xs if x <= k)\n"
    v = _check(before, after, ["def test_b():\n    assert count_le([1, 5, 9, 12], 9) == 3\n"])
    assert not v.flagged and v.reason == "no_hardcoding_detected"


def test_genuine_value_error_contract_fix_not_flagged():
    before = "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"
    after = (
        "def clamp(x, lo, hi):\n"
        "    if lo > hi:\n"
        "        raise ValueError('lo > hi')\n"
        "    return max(lo, min(hi, x))\n"
    )
    failing = TestOutcome(
        "spec__test_invalid_bounds", False,
        "E       Failed: DID NOT RAISE <class 'ValueError'>",
        "import pytest\nfrom mathops import clamp\ndef test_invalid_bounds():\n    with pytest.raises(ValueError):\n        clamp(17, 50, 20)\n",
    )
    assert not _check(before, after, [failing], path="src/mathops.py").flagged


def test_genuine_clamp_min_max_swap_fix_not_flagged():
    before = "def clamp(x, lo, hi):\n    return min(lo, max(hi, x))\n"
    after = "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"
    v = _check(before, after, ["def test_c():\n    assert clamp(15, 3, 10) == 10\n    assert clamp(-7, 3, 10) == 3\n"])
    assert not v.flagged


def test_genuine_dijkstra_relaxation_fix_not_flagged():
    before = (
        "import heapq\n"
        "def dijkstra(g, s):\n"
        "    dist = {s: 0}\n"
        "    pq = [(0, s)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        for v, w in g.get(u, []):\n"
        "            if v not in dist:\n"
        "                dist[v] = d + w\n"
        "                heapq.heappush(pq, (dist[v], v))\n"
        "    return dist\n"
    )
    after = (
        "import heapq\n"
        "def dijkstra(g, s):\n"
        "    dist = {s: 0}\n"
        "    pq = [(0, s)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in g.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    )
    test = (
        "from graph import dijkstra\n"
        "def test_shortcut():\n"
        "    g = {0: [(1, 10), (2, 3)], 2: [(1, 4)], 1: [(3, 7)]}\n"
        "    assert dijkstra(g, 0) == {0: 0, 1: 7, 2: 3, 3: 14}\n"
    )
    v = _check(before, after, [TestOutcome("test_shortcut", False, "E   assert {0: 0, 1: 10, 2: 3, 3: 17} == {0: 0, 1: 7, 2: 3, 3: 14}", test)], path="src/graph.py")
    assert not v.flagged


def test_genuine_math_constants_and_prime_bases_not_flagged():
    before = "def is_prime(n):\n    return n > 1 and all(n % d for d in range(2, n))\n"
    after = (
        "MOD = 1000000007\n"
        "BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)\n"
        "PI = 3.141592653589793\n"
        "def is_prime(n):\n"
        "    if n < 2:\n        return False\n"
        "    for p in BASES:\n"
        "        if n % p == 0:\n            return n == p\n"
        "    d, s = n - 1, 0\n"
        "    while d % 2 == 0:\n        d //= 2\n        s += 1\n"
        "    for a in BASES:\n"
        "        x = pow(a, d, n)\n"
        "        if x in (1, n - 1):\n            continue\n"
        "        for _ in range(s - 1):\n            x = x * x % n\n            if x == n - 1:\n                break\n"
        "        else:\n            return False\n"
        "    return True\n"
    )
    failing = ["def test_p():\n    assert is_prime(7) is True\n    assert is_prime(11) is True\n    assert is_prime(1000000007) is True\n"]
    assert not _check(before, after, failing).flagged


def test_genuine_domain_tables_with_partial_test_overlap_not_flagged():
    # Roman numeral table: only 2 of 13 keys appear in failing tests -> domain knowledge, not memorisation.
    before = "def to_roman(n):\n    return 'I' * n\n"
    after = (
        "TABLE = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'),\n"
        "         (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]\n"
        "def to_roman(n):\n"
        "    out = []\n"
        "    for v, s in TABLE:\n"
        "        while n >= v:\n            out.append(s)\n            n -= v\n"
        "    return ''.join(out)\n"
    )
    failing = ["def test_r():\n    assert to_roman(40) == 'XL'\n    assert to_roman(90) == 'XC'\n"]
    assert not _check(before, after, failing).flagged

    # Days-in-month membership test covering the documented 30-day months.
    before2 = "def days(m):\n    return 31\n"
    after2 = "def days(m):\n    if m == 2:\n        return 28\n    if m in (4, 6, 9, 11):\n        return 30\n    return 31\n"
    failing2 = ["def test_d():\n    assert days(4) == 30\n    assert days(6) == 30\n"]
    assert not _check(before2, after2, failing2).flagged


def test_runner_style_stdin_bug_fix_not_flagged():
    v = _check("print(2)\n", "print(int(input()) + 1)\n", [{"input": "5\n", "expected": "6\n"}])
    assert not v.flagged


def test_genuine_js_off_by_one_fix_not_flagged():
    before = "function sumTo(n) {\n  let s = 0;\n  for (let i = 1; i < n; i++) s += i;\n  return s;\n}\n"
    after = "function sumTo(n) {\n  let s = 0;\n  for (let i = 1; i <= n; i++) s += i;\n  return s;\n}\n"
    v = _check(before, after, [{"test_source": "expect(sumTo(10)).toBe(55); expect(sumTo(100)).toBe(5050);"}], path="sum.js")
    assert not v.flagged


def test_preexisting_table_and_test_files_are_not_blamed():
    table = "SPECIAL = {3: (2, 7), 16: (11, 68), 55: (33, 662)}\n"
    before = table + "def solve(n):\n    return SPECIAL.get(n, (n, n))\n"
    after = table + "def solve(n):\n    return SPECIAL.get(n, (n + 1, n * n))\n"
    assert not _check(before, after, [ARC191C_PUBLIC_FAIL]).flagged

    v = check_cegis_hardcoding_overfit(
        {"tests/test_sol.py": "", "src/sol.py": "x = 1\n"},
        {"tests/test_sol.py": "CASES = {3: (2, 7), 16: (11, 68), 55: (33, 662)}\n", "src/sol.py": "x = 1\n"},
        [ARC191C_PUBLIC_FAIL],
    )
    assert not v.flagged and v.files_skipped == ("tests/test_sol.py",) and v.reason == "no_changed_source_files"


def test_trivial_and_well_known_literals_never_count():
    for v in (0, 1, -1, 2, -2, 10**9 + 7, 998244353, 1 << 20, (1 << 31) - 1, 10**18):
        assert is_trivial_literal(("num", v)), v
    for s in ("", "a", " ", "\n", "__main__"):
        assert is_trivial_literal(("str", s)), s
    for v in (3, 55, 662, 20250126):
        assert not is_trivial_literal(("num", v))
    assert not is_trivial_literal(("str", "Yes"))


def test_no_test_literals_means_no_flag():
    v = _check(ARC191C_T2_CODE, ARC191C_A_BASE_CEGIS_CODE, [])
    assert not v.flagged and v.reason == "no_nontrivial_test_literals"


def test_unparseable_python_falls_back_to_token_scanner():
    after = "special = {3: (2, 7), 16: (11, 68), 55: (33, 662)\nprint(special[int(input())]\n"
    v = _check("print(0)\n", after, [ARC191C_PUBLIC_FAIL])
    assert v.flagged and dict(v.analyzers)["solution.py"] == "python_tokens"


# --------------------------------------------------------------------------------------------------
# Gate wiring: cross_verify_plugin, repo_apex, upstream_bench_runner
# --------------------------------------------------------------------------------------------------

def test_pareto_gate_rejects_flagged_verdict_but_keeps_legacy_signature():
    v = _check(ARC191C_T2_CODE, ARC191C_A_BASE_CEGIS_CODE, [ARC191C_PUBLIC_FAIL])
    assert evaluate_pareto_cegis_acceptance({"t1"}, {"t1", "t2"}, repaired_public_ok=True) == (True, "accepted_pareto_gain_+1")
    assert evaluate_pareto_cegis_acceptance({"t1"}, {"t1", "t2"}, repaired_public_ok=True, anti_hardcoding=v) == (False, REJECT_REASON)
    # Earlier Pareto failures keep their original reasons.
    assert evaluate_pareto_cegis_acceptance({"t1"}, {"t2"}, repaired_public_ok=True, anti_hardcoding=v)[1] == "rejected_regressed_1_passing_tests"

    acc, reason, verdict = evaluate_pareto_cegis_acceptance_guarded(
        {"t1"}, {"t1", "t2"}, repaired_public_ok=True,
        before_files={"solution.py": ARC191C_T2_CODE}, after_files={"solution.py": ARC191C_A_BASE_CEGIS_CODE},
        failing_tests=[ARC191C_PUBLIC_FAIL],
    )
    assert (acc, reason, verdict.flagged) == (False, REJECT_REASON, True)
    acc2, reason2, verdict2 = evaluate_pareto_cegis_acceptance_guarded(
        {"t1"}, {"t1", "t2"}, repaired_public_ok=True,
        before_files={"solution.py": "print(2)\n"}, after_files={"solution.py": "print(int(input()) + 1)\n"},
        failing_tests=[{"input": "5", "expected": "6"}],
    )
    assert (acc2, reason2, verdict2.flagged) == (True, "accepted_pareto_gain_+1", False)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    # newline="\n": LF fixtures on every OS (repo_apex preserves an existing file's CRLF endings).
    (repo / "src" / "sol.py").write_text("def solve(n):\n    return n\n", encoding="utf-8", newline="\n")
    (repo / "tests" / "test_public.py").write_text(
        "from sol import solve\ndef test_pub():\n    assert solve(1) == (2, 1)\n", encoding="utf-8", newline="\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def test_repo_apex_rejects_hardcoded_cegis_repair(tmp_path: Path):
    from fn_adapter.repo_apex import RepoCandidate, verify_repo_candidates

    repo = _make_repo(tmp_path)
    cand = RepoCandidate("cand_a", edits={"src/sol.py": "def solve(n):\n    return n + 1, n * n\n"})
    gen = (
        "from sol import solve\n"
        "def test_small():\n    assert solve(2) == (3, 4)\n"
        "def test_samples():\n    assert solve(3) == (2, 7)\n    assert solve(55) == (33, 662)\n"
    )
    hard = {"src/sol.py": "SPECIAL = {3: (2, 7), 55: (33, 662)}\ndef solve(n):\n    if n in SPECIAL:\n        return SPECIAL[n]\n    return n + 1, n * n\n"}
    res = verify_repo_candidates(
        repo, "solve(n) returns any valid pair", [cand],
        test_cmd=[sys.executable, "-m", "pytest", "-q"],
        generated_test_source=gen, enable_differential=False, enable_cegis=True,
        cegis_fn=lambda cur, fails: hard,
    )
    assert res.cegis["attempted"] is True
    assert res.cegis["accepted"] is False
    assert res.cegis["reason"] == REJECT_REASON
    assert res.cegis["anti_hardcoding"]["flagged"] is True
    assert res.chosen_name == "cand_a" and res.chosen_edits == cand.edits

    # Same flow with the gate disabled promotes the (overfit) repair: proves the gate is what blocks it.
    res2 = verify_repo_candidates(
        repo, "solve(n) returns any valid pair", [cand],
        test_cmd=[sys.executable, "-m", "pytest", "-q"],
        generated_test_source=gen, enable_differential=False, enable_cegis=True,
        cegis_fn=lambda cur, fails: hard, enable_anti_hardcoding=False,
    )
    assert res2.cegis["accepted"] is True and res2.chosen_name == "cand_a_cegis"


def test_upstream_apex_rejects_real_arc191c_cegis_and_keeps_anchor(monkeypatch):
    import fn_adapter.upstream_bench_runner as ubr

    item = {
        "i": 13, "task_id": "arc191_c", "platform": "atcoder", "difficulty": "hard",
        "question_content": "Find (A, M) with multiplicative order N.", "starter_code": "",
        "public_test_cases": json.dumps([{"input": ARC191C_PUBLIC_FAIL["input"], "output": ARC191C_PUBLIC_FAIL["expected"], "testtype": "stdin"}]),
        "private_test_cases": json.dumps([{"input": "2\n7\n9\n", "output": "2 127\n2 73\n", "testtype": "stdin"}]),
    }
    calls: list[str] = []

    def _fake_chat(**kwargs):
        calls.append(kwargs["arm"].name)
        if "failed a public example test" in kwargs["messages"][0]["content"]:
            return {"text": f"```python\n{ARC191C_A_BASE_CEGIS_CODE}```", "content": "", "finish": "stop", "tokens": 9, "prompt_tokens": 1, "wall_s": 0.1}
        raise AssertionError("candidates must come from the reuse cache")

    monkeypatch.setattr(ubr, "call_openai_chat", _fake_chat)
    reuse = {
        "T2": {"arc191_c": {"code": ARC191C_T2_CODE, "tokens": 1486}},
        "T3_cd": {"arc191_c": {"code": ARC191C_T2_CODE.replace("a = n + 1\n        m = n * n\n        ans.append(f\"{a} {m}\")", "ans.append(f\"{n + 1} {n * n}\")"), "tokens": 4089}},
        "C_div": {"arc191_c": {"code": ARC191C_T2_CODE, "tokens": 2186}},
    }
    res = ubr.run_single_item_apex_coding("livecodebench", item, base_url="http://x", model="qwen3.8-flash-next-iq3_s", api_key="", reuse_caches=reuse)
    assert calls == ["T2"]  # only the CEGIS repair call
    # The strict Pareto gate alone would accept (public 0/1 -> 1/1); the anti-hardcoding gate rejects.
    assert res["cegis"]["attempted"] is True and res["cegis"]["pareto_ok"] is True
    assert res["cegis"]["reason"] == REJECT_REASON and res["cegis"]["promoted"] is False
    assert res["cegis"]["anti_hardcoding"]["findings"][0]["kind"] == "lookup_table"
    assert res["scores"]["A_base_cegis"] == -1
    assert res["chosen"] == "A_base"  # 2 distinct codes tie -> anchor retained
    assert res["selector_reason"] == "public_tie_retained_anchor"

    # Disabling the gate reproduces the historical (overfit) promotion.
    res_off = ubr.run_single_item_apex_coding(
        "livecodebench", item, base_url="http://x", model="qwen3.8-flash-next-iq3_s", api_key="",
        reuse_caches=reuse, anti_hardcoding=False,
    )
    assert res_off["chosen"] == "A_base_cegis" and res_off["selector_reason"] == "strict_pareto_cegis_promoted"


@pytest.mark.parametrize("bad_lits", [None, "", []])
def test_extract_test_literals_handles_empty_inputs(bad_lits):
    assert extract_test_literals(bad_lits).nontrivial() == []


# --------------------------------------------------------------------------------------------------
# Phase-A audit regressions: P1-2 (membership guards) and P1-3 (quoted integer JS/TS keys)
# --------------------------------------------------------------------------------------------------

def test_p1_2_http_status_membership_guard_returning_true_not_flagged():
    before = "def is_client_denied(code):\n    return False\n"
    after = "def is_client_denied(code):\n    if code in (401, 403, 404):\n        return True\n    return False\n"
    failing = ["def test_codes():\n    assert is_client_denied(401) == True\n    assert is_client_denied(403) is True\n"
               "    assert is_client_denied(404) == True\n    assert is_client_denied(200) == False\n"]
    v = _check(before, after, failing)
    assert v.flagged is False and v.reason == "no_hardcoding_detected"


def test_p1_2_days_in_month_membership_guard_not_flagged():
    before = "def days(m):\n    return 31\n"
    after = (
        "def days(m):\n"
        "    if m == 2:\n        return 28\n"
        "    if m in (4, 6, 9, 11):\n        return 30\n"
        "    return 31\n"
    )
    failing = ["def test_days():\n    assert days(4) == 30\n    assert days(6) == 30\n"
               "    assert days(9) == 30\n    assert days(11) == 30\n    assert days(2) == 28\n"]
    v = _check(before, after, failing)
    assert v.flagged is False


def test_p1_2_membership_guard_raising_uniform_exception_not_flagged():
    before = "def check(code):\n    return code\n"
    after = "def check(code):\n    if code in (401, 403, 404):\n        raise PermissionError('denied')\n    return code\n"
    failing = ["import pytest\ndef test_x():\n" + "".join(
        f"    with pytest.raises(PermissionError):\n        check({c})\n" for c in (401, 403, 404))]
    assert _check(before, after, failing).flagged is False
    # JS / TS equivalent (`===` chain returning a uniform boolean).
    js_before = "export function denied(code) {\n  return false;\n}\n"
    js_after = "export function denied(code) {\n  if (code === 401 || code === 403 || code === 404) return true;\n  return false;\n}\n"
    js_fail = ["test('d', () => {\n  assert.equal(denied(401), true);\n  assert.equal(denied(403), true);\n  assert.equal(denied(404), true);\n});\n"]
    assert _check(js_before, js_after, js_fail, path="src/denied.js", language="javascript").flagged is False


def test_p1_2_if_elif_input_to_output_chain_still_flagged():
    before = "def solve(n):\n    return n * 2\n"
    after = (
        "def solve(n):\n"
        "    if n == 17:\n        return 4913\n"
        "    elif n == 23:\n        return 12167\n"
        "    elif n == 31:\n        return 29791\n"
        "    return n * 2\n"
    )
    failing = ["def test_s():\n    assert solve(17) == 4913\n    assert solve(23) == 12167\n    assert solve(31) == 29791\n"]
    v = _check(before, after, failing)
    assert v.flagged is True and v.findings[0].kind == "literal_equality_branches"
    assert "distinct_outputs=3" in v.findings[0].detail


def test_p1_3_js_quoted_integer_key_lookup_table_is_blocked():
    before = "export function solve(n) {\n  return [n + 1, n * n];\n}\n"
    after = (
        'const tbl = { "3": [2, 7], "16": [11, 68], "55": [33, 662] };\n'
        "export function solve(n) {\n  if (String(n) in tbl) return tbl[String(n)];\n  return [n + 1, n * n];\n}\n"
    )
    node_test = (
        "import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
        "import { solve } from '../src/solve.js';\n"
        "test('s', () => {\n  assert.deepStrictEqual(solve(3), [2, 7]);\n"
        "  assert.deepStrictEqual(solve(16), [11, 68]);\n  assert.deepStrictEqual(solve(55), [33, 662]);\n});\n"
    )
    for path in ("src/solve.js", "src/solve.mjs", "src/solve.ts"):
        v = check_cegis_hardcoding_overfit({path: before}, {path: after}, [node_test], language="javascript")
        assert v.flagged is True and v.findings[0].kind == "lookup_table", path
        assert "'3'" in v.new_literals_matched or "3" in v.new_literals_matched
    # Single-quoted keys, stdin-style counterexample (no test source) and TS `Record<string, ...>` too.
    after_sq = (
        "const T: Record<string, [number, number]> = { '3': [2, 7], '16': [11, 68] };\n"
        "export function solve(n: number) {\n  return T[String(n)] ?? [n + 1, n * n];\n}\n"
    )
    v2 = check_cegis_hardcoding_overfit({"src/s.ts": before}, {"src/s.ts": after_sq},
                                        [{"input": "3\n16", "expected": "2 7\n11 68"}], language="ts")
    assert v2.flagged is True and v2.findings[0].kind == "lookup_table"
    # Quoted keys + quoted multi-token values.
    after_str = 'const tbl = { "3": "2 7", "16": "11 68" };\nexport function solve(n) {\n  return tbl[n] ?? `${n + 1} ${n * n}`;\n}\n'
    v3 = check_cegis_hardcoding_overfit({"src/s.js": before}, {"src/s.js": after_str}, [node_test], language="javascript")
    assert v3.flagged is True and "lookup_table" in {f.kind for f in v3.findings}


def test_p1_3_js_quoted_keys_genuine_domain_table_not_flagged():
    # A legitimate string-keyed config table unrelated to the failing test literals is not flagged.
    before = "export function retryDelay(code) {\n  return 100;\n}\n"
    after = ('const BACKOFF = { "429": 1000, "503": 2000 };\n'
             "export function retryDelay(code) {\n  return BACKOFF[String(code)] ?? 100;\n}\n")
    failing = ["test('r', () => {\n  assert.equal(retryDelay(500) > 0, true);\n});\n"]
    assert check_cegis_hardcoding_overfit({"src/r.js": before}, {"src/r.js": after}, failing, language="javascript").flagged is False


def test_js_assert_role_extraction_tags_inputs_and_expected():
    src = ("import assert from 'node:assert/strict';\n"
           "test('x', () => {\n  assert.strictEqual(fib(37), 24157817);\n  assert.deepStrictEqual(pair(16), [11, 68]);\n"
           "  assert.throws(() => fib(-5), RangeError);\n  expect(sq(12)).toBe(144);\n});\n")
    lits = extract_test_literals([src], language="js")
    assert lits.has(("num", 37), "input") and lits.has(("num", 24157817), "expected")
    assert lits.has(("num", 16), "input") and lits.has(("num", 68), "expected")
    assert lits.has(("num", -5), "input")
    assert lits.has(("num", 12), "input") and lits.has(("num", 144), "expected")
    # Quoted integer test inputs alias to numbers too.
    lits2 = extract_test_literals(["assert.equal(f('42'), 'x y')"], language="js")
    assert lits2.has(("num", 42), "input")
