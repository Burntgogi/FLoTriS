"""Universal Checkpoint-Resumable Upstream Benchmark Runner (Local & Colab).

Evaluates the 5 paired benchmarks from `alesha-pro/Looped-Qwen3.8-Flash-Next`:
  1. `humaneval_direct` (`evalplus/humanevalplus`, 164 items, no-think)
  2. `humaneval_think`  (`evalplus/humanevalplus`, 164 items, thinking ON)
  3. `aime2025`         (`math-ai/aime25`, 30 items, thinking ON)
  4. `gpqa_diamond`     (`Idavidrein/gpqa` `gpqa_diamond`, 198 items, thinking ON)
  5. `livecodebench`    (`livecodebench/code_generation_lite`, v6 `test6.jsonl`, thinking ON)

Supports:
  - Arms: `T1`, `proxy_default`, `T2`, `T2_super`, `T3_plain`, `T3_cd` (`T=3, ω=0.15`), `C_div`, `apex`
  - Stratified LiveCodeBench v6 sampling (`head40`, `stratified40`, `all`)
  - Strict checkpoint manifest & task_id integrity checks (prevents silent v1/v6 resume mixing)
  - File-backed LiveCodeBench grader (avoids Linux ARG_MAX E2BIG) + parent-side verification + float tolerance
  - Strict Pareto CEGIS + A/B cache reuse + post-selection per-candidate audit telemetry for APEX
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Mapping, Sequence

from .cross_verify_plugin import extract_python_code_block, split_pytest_functions


@dataclass(frozen=True)
class ArmSpec:
    name: str
    loop_passes: int | None  # None = omit loop_passes (tests proxy default)
    super_scale: float | None
    loop_cd_omega: float
    temperature: float
    headers: dict[str, str]


ARM_PRESETS: dict[str, ArmSpec] = {
    "T1": ArmSpec("T1", 1, 0.0, 0.0, 0.0, {}),
    "proxy_default": ArmSpec("proxy_default", None, None, 0.0, 0.0, {}),
    "T2": ArmSpec("T2", 2, 0.0, 0.0, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "T2_super": ArmSpec("T2_super", 2, 1.0, 0.0, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "T3_plain": ArmSpec("T3_plain", 3, 0.0, 0.0, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "T3_cd": ArmSpec("T3_cd", 3, 0.0, 0.15, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "C_div": ArmSpec("C_div", 2, 0.0, 0.0, 0.65, {"X-FN-Loop-Delegate": "1"}),
}

_CODING_SUITES: frozenset[str] = frozenset({"humaneval_direct", "humaneval_think", "livecodebench"})


def strip_thinking(text: str) -> str:
    """Return only the final post-</think> answer segment when thinking tags are present."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:
        # Unclosed <think> block (truncated before final answer): keep only any prefix outside <think>
        return text.split("<think>", 1)[0].strip()
    return text.strip()


def assemble_humaneval_program(prompt: str, response_text: str, entry_point: str) -> str:
    """Assemble a runnable Python module from a HumanEval+ prompt and LLM response."""
    import textwrap

    clean = strip_thinking(response_text)
    if "```" in clean:
        code = extract_python_code_block(clean)
    else:
        code = clean.strip("\r\n") + "\n"
    if re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", code):
        preamble = []
        for ln in prompt.splitlines():
            if ln.startswith(("import ", "from ")):
                preamble.append(ln)
            elif ln.startswith(f"def {entry_point}"):
                break
        prefix = "\n".join(preamble)
        return (prefix + "\n\n" + code) if prefix else code

    lines = [ln for ln in code.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and not lines[0].startswith((" ", "\t")):
        rest_indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines[1:] if ln.strip()]
        if rest_indents and min(rest_indents) >= 4:
            lines[0] = (" " * min(rest_indents)) + lines[0]
    dedented = textwrap.dedent("\n".join(lines))
    body = "\n".join(("    " + ln if ln.strip() else "") for ln in dedented.splitlines())
    return prompt.rstrip() + "\n" + body + "\n"


def _run_python_script_isolated(script: str, *, prefix: str, timeout_s: float) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        fp = Path(td) / "eval_item.py"
        fp.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(fp)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return True, ""
            return False, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-600:]
        except subprocess.TimeoutExpired:
            return False, f"TimeoutExpired ({timeout_s}s)"
        except OSError as exc:
            return False, str(exc)


def grade_humaneval_item(prompt: str, test_code: str, entry_point: str, response_text: str, *, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Execute official HumanEval+ `check(entry_point)` inside an isolated subprocess."""
    prog = assemble_humaneval_program(prompt, response_text, entry_point)
    script = prog + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    return _run_python_script_isolated(script, prefix="heplus_", timeout_s=timeout_s)


def run_humaneval_generated_test(prompt: str, test_src: str, test_name: str, entry_point: str, response_text: str, *, timeout_s: float = 4.0) -> tuple[bool, str]:
    """Execute one synthesized `def test_*()` function against an assembled HumanEval+ candidate (without `check()`)."""
    prog = assemble_humaneval_program(prompt, response_text, entry_point)
    script = prog + "\n\n" + test_src + f"\n\n{test_name}()\n"
    return _run_python_script_isolated(script, prefix="hegen_", timeout_s=timeout_s)


def _parse_canonical_aime_int(raw: str) -> str | None:
    """Parse an exact canonical AIME integer in [0, 999]; reject fractions like '1/2' or non-integers."""
    s = raw.strip().replace(",", "").replace("$", "").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip()
    if not re.fullmatch(r"\d{1,3}", s):
        return None
    val = int(s)
    return str(val) if 0 <= val <= 999 else None


def extract_aime_answer(text: str) -> str | None:
    """Extract canonical integer answer (0..999) from an AIME math solution."""
    clean = strip_thinking(text)
    if not clean:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", clean)
    for cand in reversed(boxed):
        parsed = _parse_canonical_aime_int(cand)
        if parsed is not None:
            return parsed
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*{0,2}\$?(\d{1,3})\$?\*{0,2}\b", clean, flags=re.IGNORECASE)
    if m:
        return str(int(m[-1]))
    tail_lines = [ln.strip() for ln in clean[-200:].splitlines() if ln.strip()]
    for ln in reversed(tail_lines):
        parsed = _parse_canonical_aime_int(ln.rstrip("."))
        if parsed is not None:
            return parsed
    return None


def extract_mc_letter(text: str) -> str | None:
    """Extract multiple-choice letter A/B/C/D from GPQA-Diamond output."""
    clean = strip_thinking(text)
    if not clean:
        return None
    boxed = re.findall(r"\\boxed\{([A-Da-d])\}", clean)
    if boxed:
        return boxed[-1].upper()
    m = re.findall(r"(?:answer|choice)\s*(?:is|:)\s*\*{0,2}\(?([A-D])\)?\*{0,2}\b", clean, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"(?m)^\s*\(?([A-D])\)?[\.\s]*$", clean[-120:])
    return m2[-1].upper() if m2 else None


def _decode_lcb_tests_checked(raw: Any) -> tuple[list[dict[str, Any]], bool]:
    """Decode LiveCodeBench test payload. Returns `(tests, decode_ok)` so corrupted payloads never pass silently."""
    if raw is None or raw == "" or raw == []:
        return [], True
    if isinstance(raw, list):
        return raw, True
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s == "[]":
            return [], True
        if s.startswith("["):
            try:
                obj = json.loads(s)
                return (obj, True) if isinstance(obj, list) else ([], False)
            except Exception:
                return [], False
        try:
            dec = zlib.decompress(base64.b64decode(s))
            if dec.startswith(b"["):
                obj = json.loads(dec.decode("utf-8"))
                return (obj, True) if isinstance(obj, list) else ([], False)
            import pickle
            obj = pickle.loads(dec)
            if isinstance(obj, str):
                obj = json.loads(obj)
            if isinstance(obj, list):
                return obj, True
            return [], False
        except Exception:
            return [], False
    return [], False


def _decode_lcb_tests(raw: Any) -> list[dict[str, Any]]:
    """Decode LiveCodeBench public/private test payloads (JSON list or zlib+base64 pickled/JSON)."""
    tests, _ = _decode_lcb_tests_checked(raw)
    return tests


def _float_tokens_match(got_str: str, want_str: str, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    """Compare stdout token-by-token allowing float tolerance ONLY when expected tokens are real floats."""
    gt = got_str.split()
    wt = want_str.split()
    if len(gt) != len(wt) or not wt:
        return False
    used_float = False
    for g, w in zip(gt, wt):
        if g == w:
            continue
        # Allow float tolerance only when the expected token has decimal/exponent notation
        if not ("." in w or "e" in w.lower()):
            return False
        try:
            gf = float(g)
            wf = float(w)
        except ValueError:
            return False
        if not (math.isfinite(gf) and math.isfinite(wf)):
            return False
        if not math.isclose(gf, wf, rel_tol=rel_tol, abs_tol=abs_tol):
            return False
        used_float = True
    return used_float


def _values_match(got: Any, expected: Any, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    """Compare functional return values with exact equality (and safe float tolerance for real numbers)."""
    if type(got) is bool or type(expected) is bool:
        return type(got) is type(expected) and got == expected
    if isinstance(expected, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return math.isfinite(got) and math.isfinite(expected) and math.isclose(float(got), expected, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(expected, list) and isinstance(got, (list, tuple)):
        return len(got) == len(expected) and all(_values_match(a, b, rel_tol=rel_tol, abs_tol=abs_tol) for a, b in zip(got, expected))
    if isinstance(expected, dict) and isinstance(got, dict):
        return got.keys() == expected.keys() and all(_values_match(got[k], expected[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in expected)
    return got == expected


def grade_livecodebench_report(
    item: Mapping[str, Any],
    response_text: str,
    *,
    timeout_s: float = 6.0,
    stop_on_fail: bool = True,
) -> dict[str, Any]:
    """Grade one LiveCodeBench submission with file-backed payloads and parent-side verification."""
    code = extract_python_code_block(strip_thinking(response_text))
    pub_tests, pub_ok = _decode_lcb_tests_checked(item.get("public_test_cases"))
    priv_tests, priv_ok = _decode_lcb_tests_checked(item.get("private_test_cases"))
    if not pub_ok:
        return {"passed_count": 0, "total_count": 0, "pass_mask": [], "first_error": "infra_error:public_decode_failed", "first_fail_case": None}
    if not priv_ok:
        return {"passed_count": 0, "total_count": 0, "pass_mask": [], "first_error": "infra_error:private_decode_failed", "first_fail_case": None}
    tests = pub_tests + priv_tests
    if not tests:
        return {"passed_count": 0, "total_count": 0, "pass_mask": [], "first_error": "no_test_cases", "first_fail_case": None}

    meta = item.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = {}
    func_name = (meta or {}).get("func_name") if isinstance(meta, dict) else None

    pass_mask: list[bool] = [False] * len(tests)
    first_err = ""
    first_fail_case: dict[str, str] | None = None

    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        td_path = Path(td)
        sol_path = td_path / "solution.py"
        sol_path.write_text(code, encoding="utf-8")
        driver_path = td_path / "_lcb_driver.py"
        case_path = td_path / "_lcb_case.json"
        result_path = td_path / "_lcb_result.json"
        driver_written = False

        for idx, tc in enumerate(tests):
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            ttype = str(tc.get("testtype", "stdin")).lower()
            if ttype == "functional" and not func_name:
                err = f"infra_error:missing_func_name on test {idx}"
                if not first_err:
                    first_err = err
                if stop_on_fail:
                    break
                continue

            if ttype == "functional":
                if not driver_written:
                    driver_path.write_text(
                        "import json, sys, solution\n"
                        "case = json.loads(open(sys.argv[1], 'r', encoding='utf-8').read())\n"
                        "args = [json.loads(line) for line in case['input'].splitlines() if line.strip()]\n"
                        "fn_name = case['func_name']\n"
                        "fn = getattr(solution, fn_name, None)\n"
                        "if fn is None and hasattr(solution, 'Solution'):\n"
                        "    fn = getattr(solution.Solution(), fn_name)\n"
                        "if fn is None:\n"
                        "    raise AttributeError(f'missing function {fn_name!r}')\n"
                        "out = fn(*args)\n"
                        "with open(sys.argv[2], 'w', encoding='utf-8') as f:\n"
                        "    json.dump({'ok': True, 'value': out}, f)\n",
                        encoding="utf-8",
                    )
                    driver_written = True
                if result_path.exists():
                    result_path.unlink()
                case_path.write_text(
                    json.dumps({"input": inp, "func_name": func_name}, ensure_ascii=False),
                    encoding="utf-8",
                )
                cmd = [sys.executable, str(driver_path), str(case_path), str(result_path)]
                stdin_data = None
            else:
                cmd = [sys.executable, str(sol_path)]
                stdin_data = inp

            try:
                proc = subprocess.run(cmd, input=stdin_data, cwd=td, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                err = f"timeout on test {idx}"
                if not first_err:
                    first_err = err
                    first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp[:400], "observed": err}
                if stop_on_fail:
                    break
                continue
            except OSError as exc:
                err = str(exc)
                if not first_err:
                    first_err = err
                    first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp[:400], "observed": err}
                if stop_on_fail:
                    break
                continue

            if proc.returncode != 0:
                err = f"rc={proc.returncode} on test {idx}: {(proc.stderr or proc.stdout)[-300:]}"
                if not first_err:
                    first_err = err
                    first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp[:400], "observed": err}
                if stop_on_fail:
                    break
                continue

            if ttype == "functional":
                if not result_path.exists():
                    err = f"no_result_file on test {idx} (possible early exit)"
                    if not first_err:
                        first_err = err
                        first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp[:400], "observed": err}
                    if stop_on_fail:
                        break
                    continue
                try:
                    res_obj = json.loads(result_path.read_text(encoding="utf-8"))
                    expected_val = json.loads(exp)
                except Exception as exc:
                    err = f"result_parse_error on test {idx}: {exc}"
                    if not first_err:
                        first_err = err
                        first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp[:400], "observed": err}
                    if stop_on_fail:
                        break
                    continue
                if not (res_obj.get("ok") is True and _values_match(res_obj.get("value"), expected_val)):
                    got_repr = repr(res_obj.get("value"))[:120]
                    err = f"mismatch on test {idx}: got={got_repr} want={repr(expected_val)[:120]}"
                    if not first_err:
                        first_err = err
                        first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp[:400], "observed": got_repr}
                    if stop_on_fail:
                        break
                    continue
            else:
                got = "\n".join(ln.rstrip() for ln in (proc.stdout or "").strip().splitlines())
                want = "\n".join(ln.rstrip() for ln in exp.splitlines())
                if got != want and not _float_tokens_match(got, want):
                    err = f"mismatch on test {idx}: got={got[:120]!r} want={want[:120]!r}"
                    if not first_err:
                        first_err = err
                        first_fail_case = {"index": str(idx), "input": inp[:600], "expected": want[:400], "observed": got[:400]}
                    if stop_on_fail:
                        break
                    continue
            pass_mask[idx] = True

    return {
        "passed_count": sum(1 for x in pass_mask if x),
        "total_count": len(tests),
        "pass_mask": pass_mask,
        "first_error": first_err,
        "first_fail_case": first_fail_case,
    }


def grade_livecodebench_detailed(
    item: Mapping[str, Any],
    response_text: str,
    *,
    timeout_s: float = 6.0,
    stop_on_fail: bool = True,
) -> tuple[int, int, str]:
    """Return `(passed_count, total_count, first_error)` for one LiveCodeBench submission."""
    rep = grade_livecodebench_report(item, response_text, timeout_s=timeout_s, stop_on_fail=stop_on_fail)
    return int(rep["passed_count"]), int(rep["total_count"]), str(rep["first_error"])


def grade_livecodebench_item(item: Mapping[str, Any], response_text: str, *, timeout_s: float = 6.0) -> tuple[bool, str]:
    """Grade one LiveCodeBench v6 Python submission against all public + private test cases."""
    rep = grade_livecodebench_report(item, response_text, timeout_s=timeout_s, stop_on_fail=True)
    if rep["total_count"] == 0:
        return False, str(rep["first_error"] or "no_test_cases")
    return rep["passed_count"] == rep["total_count"], str(rep["first_error"])


def call_openai_chat(
    *,
    base_url: str,
    model: str,
    api_key: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int,
    enable_thinking: bool,
    arm: ArmSpec,
    seed: int = 42,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": arm.temperature,
        "top_p": 1.0 if arm.temperature == 0.0 else 0.95,
        "seed": seed,
        "max_tokens": int(max_tokens),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if arm.loop_passes is not None:
        body["loop_passes"] = int(arm.loop_passes)
    if arm.super_scale is not None:
        body["super_scale"] = float(arm.super_scale)
    if arm.loop_cd_omega > 0.0:
        body["loop_cd_omega"] = float(arm.loop_cd_omega)

    hdr = {"Content-Type": "application/json", **arm.headers}
    if api_key:
        hdr["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=hdr,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    full_text = f"<think>\n{reasoning}\n</think>\n{content}" if (reasoning and "</think>" not in content) else content
    usage = data.get("usage") or {}
    return {
        "text": full_text,
        "content": content,
        "finish": str(ch.get("finish_reason") or "stop"),
        "tokens": int(usage.get("completion_tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "wall_s": round(dt, 3),
    }


def select_stratified_lcb_items(
    all_items: Sequence[dict[str, Any]],
    *,
    skip_head: int = 40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Pre-stratified 40-item sample from unused LiveCodeBench v6 items (indices >= skip_head).

    Target quotas (AtCoder 21 + LeetCode 19 = 40):
      atcoder: easy 4, medium 5, hard 12
      leetcode: easy 5, medium 8, hard 6
    Deterministically seeded; preserves original order within the selected set and records `orig_i`.
    """
    pool = [dict(it, orig_i=int(it["i"])) for it in all_items[skip_head:]]
    rng = random.Random(seed)
    quotas = [
        ("atcoder", "easy", 4),
        ("atcoder", "medium", 5),
        ("atcoder", "hard", 12),
        ("leetcode", "easy", 5),
        ("leetcode", "medium", 8),
        ("leetcode", "hard", 6),
    ]
    selected: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    for plat, diff, q in quotas:
        bucket = [
            it for it in pool
            if str(it.get("platform") or "").lower() == plat
            and str(it.get("difficulty") or "").lower() == diff
            and it["task_id"] not in chosen_ids
        ]
        rng.shuffle(bucket)
        take = bucket[:q]
        selected.extend(take)
        chosen_ids.update(it["task_id"] for it in take)

    # Deterministic backfill if any quota bucket had fewer items
    target_n = sum(q for _, _, q in quotas)
    if len(selected) < target_n:
        rem = [it for it in pool if it["task_id"] not in chosen_ids]
        rng.shuffle(rem)
        selected.extend(rem[: target_n - len(selected)])

    selected.sort(key=lambda x: int(x["orig_i"]))
    for new_i, it in enumerate(selected):
        it["i"] = new_i
    return selected


def load_suite_items(
    suite: str,
    *,
    limit: int = 0,
    lcb_sample: str = "head",
    seed: int = 42,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if suite in ("humaneval_direct", "humaneval_think"):
        from datasets import load_dataset
        ds = load_dataset("evalplus/humanevalplus", split="test")
        for i, row in enumerate(ds):
            items.append({
                "i": i,
                "task_id": row["task_id"],
                "prompt": row["prompt"],
                "entry_point": row["entry_point"],
                "test": row["test"],
            })
    elif suite == "aime2025":
        from datasets import load_dataset
        ds = load_dataset("math-ai/aime25", split="test")
        for i, row in enumerate(ds):
            items.append({
                "i": i,
                "task_id": f"aime25_{row.get('id', i)}",
                "problem": row["problem"],
                "answer": str(int(str(row["answer"]).strip())),
            })
    elif suite == "gpqa_diamond":
        from datasets import load_dataset
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        for i, row in enumerate(ds):
            rng = random.Random(1000 + i)
            choices = [
                ("correct", str(row["Correct Answer"]).strip()),
                ("w1", str(row["Incorrect Answer 1"]).strip()),
                ("w2", str(row["Incorrect Answer 2"]).strip()),
                ("w3", str(row["Incorrect Answer 3"]).strip()),
            ]
            rng.shuffle(choices)
            letters = ["A", "B", "C", "D"]
            gold = letters[[k for k, _ in choices].index("correct")]
            rendered = "\n".join(f"{L}. {txt}" for L, (_, txt) in zip(letters, choices))
            items.append({
                "i": i,
                "task_id": f"gpqa_{i}",
                "question": str(row["Question"]).strip(),
                "choices_text": rendered,
                "answer": gold,
            })
    elif suite == "livecodebench":
        # Load v6 (`test6.jsonl`, 175 contamination-free problems) directly via HF Hub so datasets>=4.0 works without legacy script support.
        from huggingface_hub import hf_hub_download

        local_jsonl = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename="test6.jsonl",
            repo_type="dataset",
        )
        with open(local_jsonl, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if not line.strip():
                    continue
                row = json.loads(line)
                items.append({
                    "i": i,
                    "task_id": str(row.get("question_id") or f"lcb_{i}"),
                    "platform": str(row.get("platform") or ""),
                    "difficulty": str(row.get("difficulty") or ""),
                    "question_content": str(row["question_content"]),
                    "starter_code": str(row.get("starter_code") or ""),
                    "public_test_cases": row.get("public_test_cases"),
                    "private_test_cases": row.get("private_test_cases"),
                    "metadata": row.get("metadata"),
                })
        if lcb_sample == "stratified40":
            items = select_stratified_lcb_items(items, skip_head=40, seed=seed)
    else:
        raise ValueError(f"Unknown suite: {suite}")

    return items[:limit] if limit > 0 else items


def build_messages_for_suite(suite: str, item: Mapping[str, Any]) -> tuple[list[dict[str, str]], bool, int]:
    if suite == "humaneval_direct":
        msg = (
            "Complete the following Python function strictly according to its docstring. "
            "Return ONLY a single ```python ... ``` code block containing the complete function.\n\n"
            f"```python\n{item['prompt']}\n```"
        )
        return [{"role": "user", "content": msg}], False, 1024
    if suite == "humaneval_think":
        msg = (
            "Complete the following Python function strictly according to its docstring. "
            "Return the complete function inside a single ```python ... ``` code block.\n\n"
            f"```python\n{item['prompt']}\n```"
        )
        return [{"role": "user", "content": msg}], True, 8192
    if suite == "aime2025":
        msg = (
            "Solve the following math competition problem step by step. "
            "Put your final integer answer inside \\boxed{...}.\n\n"
            f"{item['problem']}"
        )
        return [{"role": "user", "content": msg}], True, 24576
    if suite == "gpqa_diamond":
        msg = (
            "Answer the following multiple-choice science question carefully. "
            "Put ONLY the single final letter (A, B, C, or D) inside \\boxed{...}.\n\n"
            f"{item['question']}\n\n{item['choices_text']}"
        )
        return [{"role": "user", "content": msg}], True, 24576
    if suite == "livecodebench":
        starter = f"\n\nStarter code:\n```python\n{item['starter_code']}\n```" if item.get("starter_code") else ""
        msg = (
            "Solve the following competitive programming problem in Python 3. "
            "Return ONLY the complete solution inside a single ```python ... ``` code block.\n\n"
            f"{item['question_content']}{starter}"
        )
        return [{"role": "user", "content": msg}], True, 24576
    raise ValueError(suite)


def grade_suite_item(suite: str, item: Mapping[str, Any], response_text: str) -> tuple[bool, str]:
    if suite in ("humaneval_direct", "humaneval_think"):
        return grade_humaneval_item(item["prompt"], item["test"], item["entry_point"], response_text)
    if suite == "aime2025":
        pred = extract_aime_answer(response_text)
        ok = pred == str(item["answer"])
        return ok, f"pred={pred!r} gold={item['answer']!r}"
    if suite == "gpqa_diamond":
        pred = extract_mc_letter(response_text)
        ok = pred == str(item["answer"])
        return ok, f"pred={pred!r} gold={item['answer']!r}"
    if suite == "livecodebench":
        return grade_livecodebench_item(item, response_text)
    raise ValueError(suite)


def _load_reuse_cache(reuse_dir: Path, suite: str, arm_name: str) -> dict[str, dict[str, Any]]:
    """Load prior completed records keyed by `task_id` for zero-cost APEX A/B candidate reuse."""
    p = reuse_dir / f"{suite}__{arm_name}.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            tid = str(obj.get("task_id") or "")
            code = str(obj.get("code") or "")
            if tid and code.strip():
                out[tid] = obj
        except Exception:
            continue
    return out


def run_single_item_apex_coding(
    suite: str,
    item: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens_override: int | None = None,
    reuse_caches: Mapping[str, Mapping[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Zero-leakage 3-candidate APEX verification for standalone coding items (HumanEval+ / LiveCodeBench)."""
    if suite not in _CODING_SUITES:
        raise ValueError(f"APEX arm is only supported on coding suites {sorted(_CODING_SUITES)}, got {suite!r}")

    msgs, think, default_max = build_messages_for_suite(suite, item)
    max_tok = max_tokens_override or default_max
    cands = [
        ("A_base", "T2", ARM_PRESETS["T2"], 42),
        ("B_cd", "T3_cd", ARM_PRESETS["T3_cd"], 42),
        ("C_div", "C_div", ARM_PRESETS["C_div"], 101),
    ]
    outs: list[tuple[str, dict[str, Any], bool]] = []
    tot_tokens = 0
    tot_wall = 0.0
    tid = str(item["task_id"])

    for nm, arm_key, spec, sd in cands:
        cached = (reuse_caches or {}).get(arm_key, {}).get(tid)
        if cached and str(cached.get("code") or "").strip():
            reused_resp = {
                "text": f"```python\n{cached['code']}\n```",
                "content": f"```python\n{cached['code']}\n```",
                "finish": str(cached.get("finish") or "stop"),
                "tokens": int(cached.get("tokens") or 0),
                "prompt_tokens": int(cached.get("prompt_tokens") or 0),
                "wall_s": float(cached.get("wall_s") or 0.0),
            }
            outs.append((nm, reused_resp, True))
        else:
            r = call_openai_chat(
                base_url=base_url, model=model, api_key=api_key,
                messages=msgs, max_tokens=max_tok, enable_thinking=think, arm=spec, seed=sd,
            )
            tot_tokens += r["tokens"]
            tot_wall += r["wall_s"]
            outs.append((nm, r, False))

    selector_reason = "anchor_default"
    pub_scores: dict[str, int] = {}

    if suite in ("humaneval_direct", "humaneval_think"):
        test_prompt = (
            "Write 6 to 10 fast, independent `def test_...():` pytest assertions for the function below "
            "strictly from its docstring (boundary, empty, negative, duplicate, tie cases). "
            "Assume the function is already imported in scope. Return ONLY a ```python ... ``` block.\n\n"
            f"```python\n{item['prompt']}\n```"
        )
        tgen = call_openai_chat(
            base_url=base_url, model=model, api_key=api_key,
            messages=[{"role": "user", "content": test_prompt}],
            max_tokens=1536, enable_thinking=False, arm=ARM_PRESETS["T2"], seed=42,
        )
        tot_tokens += tgen["tokens"]
        tot_wall += tgen["wall_s"]
        tests = split_pytest_functions(extract_python_code_block(tgen["text"]))
        scores = {nm: 0 for nm, _, _ in outs}
        for tname, tsrc in tests:
            res_flags = []
            for nm, r, _ in outs:
                ok, _ = run_humaneval_generated_test(item["prompt"], tsrc, tname, item["entry_point"], r["text"], timeout_s=4.0)
                res_flags.append(ok)
            if any(res_flags):
                for (nm, _, _), ok in zip(outs, res_flags):
                    if ok:
                        scores[nm] += 1
        chosen_nm, chosen_r, _ = max(outs, key=lambda x: scores[x[0]])
        selector_reason = "humaneval_codet_score"
    else:
        # LiveCodeBench APEX:
        # 1. Score all candidates on public_test_cases with full pass masks (same timeout=6.0s as final grader).
        # 2. If best candidate still fails public tests, run 1 Strict-Pareto CEGIS repair pass (superset mask required!).
        # 3. Only if >=3 DISTINCT code candidates tie at the top public score, run stdin edge-input consensus voting
        #    (skip for <=2 tied candidates where count>=2 majority cannot break a 2-way tie).
        pub_tests = _decode_lcb_tests(item.get("public_test_cases"))
        pub_item = {**item, "private_test_cases": []}
        scores: dict[str, int] = {}
        pub_reports: dict[str, dict[str, Any]] = {}
        pub_total = len(pub_tests)
        for nm, r, _ in outs:
            if pub_tests:
                rep = grade_livecodebench_report(pub_item, r["text"], timeout_s=6.0, stop_on_fail=False)
                scores[nm] = int(rep["passed_count"])
                pub_scores[nm] = int(rep["passed_count"])
                pub_reports[nm] = rep
            else:
                scores[nm] = 0
                pub_scores[nm] = 0
                pub_reports[nm] = {"passed_count": 0, "total_count": 0, "pass_mask": [], "first_error": "", "first_fail_case": None}

        # Step 2: Strict-Pareto CEGIS repair when best candidate still misses >=1 public test
        best_nm, best_r, _ = max(outs, key=lambda x: scores[x[0]])
        if pub_total > 0 and scores[best_nm] < pub_total:
            best_code = extract_python_code_block(strip_thinking(best_r["text"]))
            best_rep = pub_reports[best_nm]
            best_mask: list[bool] = list(best_rep["pass_mask"])
            fail_case = best_rep.get("first_fail_case") or {}
            starter_block = f"\nStarter signature:\n```python\n{item['starter_code']}\n```\n" if item.get("starter_code") else ""
            cegis_msg = (
                "Your previous Python solution failed a public example test.\n"
                f"Error: {best_rep['first_error']}\n"
                f"Failing public input:\n```\n{fail_case.get('input', '')}\n```\n"
                f"Expected output:\n```\n{fail_case.get('expected', '')}\n```\n"
                f"Observed output/error:\n```\n{fail_case.get('observed', '')}\n```\n"
                f"{starter_block}"
                f"Problem:\n{item['question_content']}\n\n"
                f"Previous code:\n```python\n{best_code}\n```\n\n"
                "Fix the bug while keeping all previously passing public examples intact. "
                "Return ONLY the complete corrected Python solution inside one ```python ... ``` block."
            )
            rep_resp = call_openai_chat(
                base_url=base_url, model=model, api_key=api_key,
                messages=[{"role": "user", "content": cegis_msg}],
                max_tokens=min(max_tok, 12288), enable_thinking=True, arm=ARM_PRESETS["T2"], seed=77,
            )
            tot_tokens += rep_resp["tokens"]
            tot_wall += rep_resp["wall_s"]
            rep_eval = grade_livecodebench_report(pub_item, rep_resp["text"], timeout_s=6.0, stop_on_fail=False)
            rep_mask: list[bool] = list(rep_eval["pass_mask"])
            rep_pc = int(rep_eval["passed_count"])
            cegis_nm = f"{best_nm}_cegis"
            pub_scores[cegis_nm] = rep_pc
            pub_reports[cegis_nm] = rep_eval
            # Strict Pareto Gate: zero regressions on previously passing public tests AND strict pass increase!
            zero_reg = (len(rep_mask) == len(best_mask)) and all(rep_mask[k] for k, ok in enumerate(best_mask) if ok)
            if zero_reg and rep_pc > scores[best_nm]:
                scores[cegis_nm] = rep_pc
                outs.append((cegis_nm, rep_resp, False))
                selector_reason = "strict_pareto_cegis_promoted"
            else:
                scores[cegis_nm] = -1  # recorded as rejected

        # Step 3: Deduplicated edge-input consensus voting ONLY when >=3 DISTINCT code candidates tie
        top_pub = max(scores[nm] for nm, _, _ in outs)
        tied = [(nm, r) for nm, r, _ in outs if scores[nm] == top_pub]
        # Deduplicate identical extracted code so duplicate code cannot cast 2 votes!
        unique_tied: list[tuple[str, dict[str, Any], str]] = []
        seen_code: set[str] = set()
        for nm, r in tied:
            c_norm = extract_python_code_block(strip_thinking(r["text"])).strip()
            if c_norm not in seen_code:
                seen_code.add(c_norm)
                unique_tied.append((nm, r, c_norm))

        if len(unique_tied) >= 3:
            sample_ttype = str((pub_tests[0].get("testtype", "stdin") if pub_tests else "stdin")).lower()
            if sample_ttype == "stdin":
                edge_prompt = (
                    "Generate 6 small, valid edge-case stdin inputs for the competitive programming problem below "
                    "(minimum bounds, equal elements, all-zeros/negatives, tricky corner cases). "
                    "Return ONLY a JSON list of raw stdin strings (e.g. [\"1\\n0\\n\", ...]).\n\n"
                    f"{item['question_content'][:3500]}"
                )
                egen = call_openai_chat(
                    base_url=base_url, model=model, api_key=api_key,
                    messages=[{"role": "user", "content": edge_prompt}],
                    max_tokens=1024, enable_thinking=False, arm=ARM_PRESETS["T2"], seed=42,
                )
                tot_tokens += egen["tokens"]
                tot_wall += egen["wall_s"]
                edge_inputs: list[str] = []
                try:
                    m_e = re.search(r"\[.*\]", egen["text"], flags=re.DOTALL)
                    if m_e:
                        parsed_e = json.loads(m_e.group(0))
                        if isinstance(parsed_e, list):
                            edge_inputs = [str(x) for x in parsed_e[:6] if isinstance(x, str) and x.strip()]
                except Exception:
                    edge_inputs = []
                if edge_inputs:
                    outputs_by_cand: dict[str, list[str | None]] = {}
                    for nm, _, c_code in unique_tied:
                        res_list: list[str | None] = []
                        with tempfile.TemporaryDirectory(prefix="lcb_edge_") as td:
                            sp = Path(td) / "sol.py"
                            sp.write_text(c_code, encoding="utf-8")
                            for einp in edge_inputs:
                                try:
                                    pr = subprocess.run(
                                        [sys.executable, str(sp)], input=einp, cwd=td,
                                        capture_output=True, text=True, timeout=4.0,
                                    )
                                    res_list.append(pr.stdout.strip() if pr.returncode == 0 else None)
                                except Exception:
                                    res_list.append(None)
                        outputs_by_cand[nm] = res_list
                    for k_i in range(len(edge_inputs)):
                        vals = [outputs_by_cand[nm][k_i] for nm, _, _ in unique_tied if outputs_by_cand[nm][k_i] is not None]
                        if not vals:
                            continue
                        best_val = max(set(vals), key=vals.count)
                        if vals.count(best_val) >= 2:
                            for nm, _, _ in unique_tied:
                                if outputs_by_cand[nm][k_i] == best_val:
                                    scores[nm] += 1
                    selector_reason = "public_plus_3way_edge_consensus"
        elif selector_reason == "anchor_default":
            selector_reason = "public_score_strict_win" if len(tied) == 1 else "public_tie_retained_anchor"

        chosen_nm, chosen_r, _ = max(outs, key=lambda x: scores[x[0]])

    # Final grading AFTER selection is locked (0% leakage), plus post-selection audit of all candidates
    passed, err = grade_suite_item(suite, item, chosen_r["text"])
    candidate_audit: dict[str, dict[str, Any]] = {}
    for nm, r, reused in outs:
        if nm == chosen_nm:
            c_pass, c_err = passed, err
        else:
            c_pass, c_err = grade_suite_item(suite, item, r["text"])
        candidate_audit[nm] = {
            "public_score": pub_scores.get(nm),
            "total_score": scores.get(nm),
            "hidden_passed": c_pass,
            "hidden_error": "" if c_pass else c_err[:200],
            "tokens": int(r["tokens"]),
            "wall_s": float(r["wall_s"]),
            "reused": reused,
        }

    return {
        "i": item["i"],
        "orig_i": item.get("orig_i", item["i"]),
        "task_id": item["task_id"],
        "platform": item.get("platform", ""),
        "difficulty": item.get("difficulty", ""),
        "arm": "apex",
        "chosen": chosen_nm,
        "selector_reason": selector_reason,
        "scores": scores,
        "candidate_audit": candidate_audit,
        "passed": passed,
        "error": err,
        "tokens": tot_tokens,
        "finish": chosen_r["finish"],
        "wall_s": round(tot_wall, 3),
        "code": extract_python_code_block(strip_thinking(chosen_r["text"])),
        "text": chosen_r["text"][:4000],
    }


def load_completed_indices(
    jsonl_path: Path,
    *,
    expected_items: Sequence[Mapping[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Load checkpointed JSONL records, verifying task_id alignment when expected_items is given."""
    done: dict[int, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    expected_by_i = {int(it["i"]): str(it["task_id"]) for it in (expected_items or ())}
    for ln_no, ln in enumerate(jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            idx = int(obj["i"])
        except Exception:
            continue
        if expected_by_i:
            exp_tid = expected_by_i.get(idx)
            got_tid = str(obj.get("task_id") or "")
            if exp_tid is not None and got_tid != exp_tid:
                raise ValueError(
                    f"Checkpoint task_id mismatch in {jsonl_path} line {ln_no}: "
                    f"index {idx} has {got_tid!r}, expected {exp_tid!r}. "
                    "Use a fresh --out directory instead of mixing dataset splits/versions!"
                )
        done[idx] = obj
    return done


def _ensure_trailing_newline(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


def _validate_or_write_manifest(
    out_dir: Path,
    suite: str,
    items: Sequence[Mapping[str, Any]],
    *,
    lcb_sample: str,
    seed: int,
    base_url: str,
    model: str,
) -> None:
    """Lock suite item_ids_sha256 in out_dir/run_manifest.json to prevent silent cross-split resumption."""
    ids = [str(it["task_id"]) for it in items]
    ids_hash = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    mpath = out_dir / f"manifest__{suite}.json"
    cur = {
        "suite": suite,
        "lcb_sample": lcb_sample if suite == "livecodebench" else "default",
        "seed": seed,
        "n": len(ids),
        "item_ids_sha256": ids_hash,
        "first_10_ids": ids[:10],
        "runner_sha256": runner_hash,
        "base_url": base_url,
        "model": model,
    }
    if mpath.exists():
        prev = json.loads(mpath.read_text(encoding="utf-8"))
        if prev.get("item_ids_sha256") != ids_hash:
            raise ValueError(
                f"Manifest mismatch in {mpath}: previous item_ids_sha256={prev.get('item_ids_sha256')} "
                f"(first={prev.get('first_10_ids', [])[:3]}) != current {ids_hash} (first={ids[:3]}). "
                "Refusing to mix incompatible runs in the same --out directory."
            )
    else:
        mpath.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")


def run_suite_arm(
    suite: str,
    arm_name: str,
    items: Sequence[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    api_key: str,
    out_dir: Path,
    concurrency: int = 1,
    max_tokens_override: int | None = None,
    lcb_sample: str = "head",
    seed: int = 42,
    reuse_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _validate_or_write_manifest(out_dir, suite, items, lcb_sample=lcb_sample, seed=seed, base_url=base_url, model=model)
    jsonl_path = out_dir / f"{suite}__{arm_name}.jsonl"
    done = load_completed_indices(jsonl_path, expected_items=items)
    _ensure_trailing_newline(jsonl_path)
    pending = [it for it in items if it["i"] not in done]
    write_lock = threading.Lock()

    reuse_caches: dict[str, dict[str, dict[str, Any]]] = {}
    if arm_name == "apex":
        rdir = reuse_dir or out_dir
        for rk in ("T2", "T3_cd", "C_div"):
            c = _load_reuse_cache(rdir, suite, rk)
            if c:
                reuse_caches[rk] = c

    print(
        f"[UPSTREAM] suite={suite} arm={arm_name} total={len(items)} resumed={len(done)} pending={len(pending)} "
        f"conc={concurrency} reuse={ {k: len(v) for k, v in reuse_caches.items()} }",
        flush=True,
    )

    def _work(item: dict[str, Any]) -> dict[str, Any]:
        if arm_name == "apex":
            return run_single_item_apex_coding(
                suite, item, base_url=base_url, model=model, api_key=api_key,
                max_tokens_override=max_tokens_override,
                reuse_caches=reuse_caches,
            )
        spec = ARM_PRESETS[arm_name]
        msgs, think, default_max = build_messages_for_suite(suite, item)
        r = call_openai_chat(
            base_url=base_url, model=model, api_key=api_key,
            messages=msgs, max_tokens=max_tokens_override or default_max,
            enable_thinking=think, arm=spec, seed=seed,
        )
        passed, err = grade_suite_item(suite, item, r["text"])
        return {
            "i": item["i"],
            "orig_i": item.get("orig_i", item["i"]),
            "task_id": item["task_id"],
            "platform": item.get("platform", ""),
            "difficulty": item.get("difficulty", ""),
            "arm": arm_name,
            "T": spec.loop_passes,
            "omega": spec.loop_cd_omega,
            "passed": passed,
            "error": err,
            "tokens": r["tokens"],
            "prompt_tokens": r["prompt_tokens"],
            "finish": r["finish"],
            "wall_s": r["wall_s"],
            "content": r["content"][-4000:] if suite in ("aime2025", "gpqa_diamond") else "",
            "code": extract_python_code_block(strip_thinking(r["text"])) if suite in _CODING_SUITES else "",
            "text": r["text"][:4000],
        }

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = {ex.submit(_work, it): it for it in pending}
            for fut in as_completed(futs):
                it = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    print(f"[ERROR] suite={suite} arm={arm_name} i={it['i']} task_id={it['task_id']}: {exc}", flush=True)
                    raise
                with write_lock:
                    done[rec["i"]] = rec
                    with jsonl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_now = len(done)
                    p_now = sum(1 for v in done.values() if v["passed"])
                    if n_now % 10 == 0 or n_now == len(items):
                        print(
                            f"[{suite}:{arm_name}] {n_now}/{len(items)} pass={p_now}/{n_now} ({100.0*p_now/n_now:.1f}%) "
                            f"last_tok={rec['tokens']} last_s={rec['wall_s']:.1f}s",
                            flush=True,
                        )

    ordered = [done[it["i"]] for it in items if it["i"] in done]
    n = len(ordered)
    passed = sum(1 for r in ordered if r["passed"])
    tot_tok = sum(r["tokens"] for r in ordered)
    tot_wall = sum(r["wall_s"] for r in ordered)
    caps = sum(1 for r in ordered if r.get("finish") == "length")
    return {
        "suite": suite,
        "arm": arm_name,
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "mean_tokens": round(tot_tok / max(1, n), 1),
        "total_wall_s": round(tot_wall, 1),
        "mean_tok_s": round(tot_tok / max(tot_wall, 1e-6), 1),
        "length_caps": caps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Checkpoint-Resumable Upstream 5-Suite Benchmark Runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:18091")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--api-key-env", default="STRATA_API_KEY")
    ap.add_argument("--suites", default="humaneval_direct,humaneval_think")
    ap.add_argument("--arms", default="T1,proxy_default,T2")
    ap.add_argument("--limit", type=int, default=0, help="0 = full suite")
    ap.add_argument("--lcb-sample", choices=("head", "stratified40"), default="head",
                    help="LiveCodeBench v6 sampling: 'head' (sequential) or 'stratified40' (unused 135 -> 40 AtCoder+LeetCode)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-dir", type=Path, default=None, help="Optional dir containing prior T2/T3_cd JSONLs for APEX reuse")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=0, help="Optional max_tokens override")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for s in suites:
        for a in arms:
            if a == "apex" and s not in _CODING_SUITES:
                raise ValueError(f"Unsupported suite/arm combination: suite={s!r} with arm='apex'")
            if a != "apex" and a not in ARM_PRESETS:
                raise ValueError(f"Unknown arm: {a!r}. Available: {sorted(ARM_PRESETS) + ['apex']}")

    max_tok_ov = args.max_tokens if args.max_tokens > 0 else None

    results: dict[str, dict[str, Any]] = {}
    for suite in suites:
        items = load_suite_items(suite, limit=args.limit, lcb_sample=args.lcb_sample, seed=args.seed)
        results[suite] = {}
        for arm in arms:
            results[suite][arm] = run_suite_arm(
                suite, arm, items,
                base_url=args.base_url, model=args.model, api_key=api_key,
                out_dir=args.out, concurrency=args.concurrency,
                max_tokens_override=max_tok_ov,
                lcb_sample=args.lcb_sample,
                seed=args.seed,
                reuse_dir=args.reuse_dir,
            )
            (args.out / "summary.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    print("=== UPSTREAM BENCH SUMMARY ===", json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
