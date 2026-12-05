"""Universal Checkpoint-Resumable Upstream Benchmark Runner (Hikari & Colab vLLM).

Evaluates the 5 paired benchmarks from `alesha-pro/Looped-Qwen3.8-Flash-Next`:
  1. `humaneval_direct` (`evalplus/humanevalplus`, 164 items, no-think)
  2. `humaneval_think`  (`evalplus/humanevalplus`, 164 items, thinking ON)
  3. `aime2025`         (`math-ai/aime25`, 30 items, thinking ON)
  4. `gpqa_diamond`     (`Idavidrein/gpqa` `gpqa_diamond`, 198 items, thinking ON)
  5. `livecodebench`    (`livecodebench/code_generation_lite`, release_v6, thinking ON)

Supports:
  - Arms: `T1`, `proxy_default`, `T2`, `T3_cd` (`T=3, loop_cd_omega=0.15`), `T2_super`, `apex`
  - Works identically on Hikari (`--concurrency 1`, `:18091` or `:18081`) and Colab vLLM (`--concurrency 24`)
  - Atomic JSONL checkpointing with automatic resume on restart (0 duplicate LLM calls)
  - Strict zero-leakage grading (hidden tests never exposed to solver or APEX selector)
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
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
    loop_passes: int | None  # None = omit loop_passes (tests proxy default!)
    super_scale: float | None
    loop_cd_omega: float
    temperature: float
    headers: dict[str, str]


ARM_PRESETS: dict[str, ArmSpec] = {
    "T1": ArmSpec("T1", 1, 0.0, 0.0, 0.0, {}),
    "proxy_default": ArmSpec("proxy_default", None, None, 0.0, 0.0, {}),
    "T2": ArmSpec("T2", 2, 0.0, 0.0, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "T2_super": ArmSpec("T2_super", 2, 1.0, 0.0, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "T3_cd": ArmSpec("T3_cd", 3, 0.0, 0.15, 0.0, {"X-FN-Loop-Delegate": "1"}),
    "C_div": ArmSpec("C_div", 2, 0.0, 0.0, 0.65, {"X-FN-Loop-Delegate": "1"}),
}


def strip_thinking(text: str) -> str:
    """Return only the final post-</think> answer segment when thinking tags are present."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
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
        # Preserve top-level imports & helper definitions from prompt that model may omit
        preamble = []
        for ln in prompt.splitlines():
            if ln.startswith(("import ", "from ")):
                preamble.append(ln)
            elif ln.startswith(f"def {entry_point}"):
                break
        prefix = "\n".join(preamble)
        return (prefix + "\n\n" + code) if prefix else code

    # Model returned only the function body: preserve relative indentation cleanly!
    lines = [ln for ln in code.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and not lines[0].startswith((" ", "\t")):
        # Check if subsequent non-empty lines were indented (strip() ate line 0's leading spaces)
        rest_indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines[1:] if ln.strip()]
        if rest_indents and min(rest_indents) >= 4:
            lines[0] = (" " * min(rest_indents)) + lines[0]
    dedented = textwrap.dedent("\n".join(lines))
    body = "\n".join(("    " + ln if ln.strip() else "") for ln in dedented.splitlines())
    return prompt.rstrip() + "\n" + body + "\n"


def grade_humaneval_item(prompt: str, test_code: str, entry_point: str, response_text: str, *, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Execute official HumanEval+ `check(entry_point)` inside an isolated subprocess."""
    prog = assemble_humaneval_program(prompt, response_text, entry_point)
    script = prog + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="heplus_") as td:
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


def extract_aime_answer(text: str) -> str | None:
    """Extract canonical integer answer (0..999) from an AIME math solution."""
    clean = strip_thinking(text)
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", clean)
    for cand in reversed(boxed):
        digits = re.sub(r"[^0-9-]", "", cand.strip())
        if digits and digits.lstrip("-").isdigit():
            return str(int(digits))
    m = re.findall(r"(?:answer\s*(?:is|:)\s*\*{0,2})(-?\d{1,4})\b", clean, flags=re.IGNORECASE)
    if m:
        return str(int(m[-1]))
    tail_nums = re.findall(r"\b(\d{1,3})\b", clean[-200:])
    return str(int(tail_nums[-1])) if tail_nums else None


def extract_mc_letter(text: str) -> str | None:
    """Extract multiple-choice letter A/B/C/D from GPQA-Diamond output."""
    clean = strip_thinking(text)
    boxed = re.findall(r"\\boxed\{([A-Da-d])\}", clean)
    if boxed:
        return boxed[-1].upper()
    m = re.findall(r"(?:answer|choice)\s*(?:is|:)\s*\*{0,2}\(?([A-D])\)?\*{0,2}\b", clean, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"(?m)^\s*\(?([A-D])\)?[\.\s]*$", clean[-120:])
    return m2[-1].upper() if m2 else None


def _decode_lcb_tests(raw: Any) -> list[dict[str, Any]]:
    """Decode LiveCodeBench public/private test payloads (JSON list or zlib+base64 pickled/JSON)."""
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            return json.loads(s)
        try:
            dec = zlib.decompress(base64.b64decode(s))
            if dec.startswith(b"["):
                return json.loads(dec.decode("utf-8"))
            import pickle
            obj = pickle.loads(dec)
            if isinstance(obj, str):
                return json.loads(obj)
            if isinstance(obj, list):
                return obj
        except Exception:
            return []
    return []


def grade_livecodebench_detailed(
    item: Mapping[str, Any],
    response_text: str,
    *,
    timeout_s: float = 6.0,
    stop_on_fail: bool = True,
) -> tuple[int, int, str]:
    """Grade one LiveCodeBench Python submission using file-backed test payloads (avoids ARG_MAX E2BIG).

    Returns `(passed_count, total_count, first_error)`.
    """
    code = extract_python_code_block(strip_thinking(response_text))
    tests = _decode_lcb_tests(item.get("public_test_cases")) + _decode_lcb_tests(item.get("private_test_cases"))
    if not tests:
        return 0, 0, "no_test_cases"

    meta = item.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = {}
    func_name = (meta or {}).get("func_name") if isinstance(meta, dict) else None

    passed_cnt = 0
    first_err = ""
    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        td_path = Path(td)
        sol_path = td_path / "solution.py"
        sol_path.write_text(code, encoding="utf-8")
        driver_path = td_path / "_lcb_driver.py"
        case_path = td_path / "_lcb_case.json"
        driver_written = False

        for idx, tc in enumerate(tests):
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            ttype = str(tc.get("testtype", "stdin")).lower()
            if ttype == "functional" and func_name:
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
                        "expected = json.loads(case['output'])\n"
                        "assert out == expected, f'got {out!r} != {expected!r}'\n",
                        encoding="utf-8",
                    )
                    driver_written = True
                case_path.write_text(
                    json.dumps({"input": inp, "output": exp, "func_name": func_name}, ensure_ascii=False),
                    encoding="utf-8",
                )
                cmd = [sys.executable, str(driver_path), str(case_path)]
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
                if stop_on_fail:
                    return passed_cnt, len(tests), first_err
                continue
            except OSError as exc:
                err = str(exc)
                if not first_err:
                    first_err = err
                if stop_on_fail:
                    return passed_cnt, len(tests), first_err
                continue
            if proc.returncode != 0:
                err = f"rc={proc.returncode} on test {idx}: {(proc.stderr or proc.stdout)[-300:]}"
                if not first_err:
                    first_err = err
                if stop_on_fail:
                    return passed_cnt, len(tests), first_err
                continue
            if ttype != "functional":
                got = "\n".join(ln.rstrip() for ln in (proc.stdout or "").strip().splitlines())
                want = "\n".join(ln.rstrip() for ln in exp.splitlines())
                if got != want:
                    err = f"mismatch on test {idx}: got={got[:120]!r} want={want[:120]!r}"
                    if not first_err:
                        first_err = err
                    if stop_on_fail:
                        return passed_cnt, len(tests), first_err
                    continue
            passed_cnt += 1
    return passed_cnt, len(tests), first_err


def grade_livecodebench_item(item: Mapping[str, Any], response_text: str, *, timeout_s: float = 6.0) -> tuple[bool, str]:
    """Grade one LiveCodeBench v6 Python submission against all public + private test cases."""
    passed_cnt, total_cnt, first_err = grade_livecodebench_detailed(item, response_text, timeout_s=timeout_s, stop_on_fail=True)
    if total_cnt == 0:
        return False, first_err or "no_test_cases"
    return passed_cnt == total_cnt, first_err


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


def load_suite_items(suite: str, *, limit: int = 0) -> list[dict[str, Any]]:
    from datasets import load_dataset

    items: list[dict[str, Any]] = []
    if suite in ("humaneval_direct", "humaneval_think"):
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
        ds = load_dataset("math-ai/aime25", split="test")
        for i, row in enumerate(ds):
            items.append({
                "i": i,
                "task_id": f"aime25_{row.get('id', i)}",
                "problem": row["problem"],
                "answer": str(int(str(row["answer"]).strip())),
            })
    elif suite == "gpqa_diamond":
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
                    "question_content": str(row["question_content"]),
                    "starter_code": str(row.get("starter_code") or ""),
                    "public_test_cases": row.get("public_test_cases"),
                    "private_test_cases": row.get("private_test_cases"),
                    "metadata": row.get("metadata"),
                })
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


def run_single_item_apex_coding(
    suite: str,
    item: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Zero-leakage 3-candidate CodeT cross-verification for standalone coding items (HumanEval+ / LiveCodeBench)."""
    msgs, think, default_max = build_messages_for_suite(suite, item)
    max_tok = max_tokens_override or default_max
    cands = [
        ("A_base", ARM_PRESETS["T2"], 42),
        ("B_cd", ARM_PRESETS["T3_cd"], 42),
        ("C_div", ARM_PRESETS["C_div"], 101),
    ]
    outs = []
    tot_tokens = 0
    tot_wall = 0.0
    for nm, spec, sd in cands:
        r = call_openai_chat(
            base_url=base_url, model=model, api_key=api_key,
            messages=msgs, max_tokens=max_tok, enable_thinking=think, arm=spec, seed=sd,
        )
        tot_tokens += r["tokens"]
        tot_wall += r["wall_s"]
        outs.append((nm, r))

    # Synthesize independent edge-case assert tests strictly from problem prompt (zero hidden leakage)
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
        scores = {nm: 0 for nm, _ in outs}
        valid = 0
        for tname, tsrc in tests:
            res_flags = []
            for nm, r in outs:
                prog = assemble_humaneval_program(item["prompt"], r["text"], item["entry_point"])
                ok, _ = grade_humaneval_item(item["prompt"], tsrc + f"\n{tname}()\n", item["entry_point"], r["text"], timeout_s=4.0)
                res_flags.append(ok)
            if any(res_flags):
                valid += 1
                for (nm, _), ok in zip(outs, res_flags):
                    if ok:
                        scores[nm] += 1
        # Anchor tie-breaking: outs[0] is A_base
        chosen_nm, chosen_r = max(outs, key=lambda x: scores[x[0]])
    else:
        # LiveCodeBench APEX:
        # 1. Score all candidates on full public_test_cases (count passed, zero hidden leakage).
        # 2. If the best candidate still fails any public test, run 1 Pareto-gated CEGIS repair pass.
        # 3. If >=2 distinct code candidates tie on public tests, break ties via self-consistency
        #    on independently synthesized small edge-case inputs (problem statement only, no candidate diffs).
        pub_tests = _decode_lcb_tests(item.get("public_test_cases"))
        pub_item = {**item, "private_test_cases": []}
        scores: dict[str, int] = {}
        pub_errs: dict[str, str] = {}
        pub_total = len(pub_tests)
        for nm, r in outs:
            if pub_tests:
                pc, _, perr = grade_livecodebench_detailed(pub_item, r["text"], timeout_s=4.0, stop_on_fail=False)
                scores[nm] = pc
                pub_errs[nm] = perr
            else:
                scores[nm] = 0
                pub_errs[nm] = ""

        # Step 2: Pareto-gated CEGIS repair when best candidate misses public tests
        best_nm, best_r = max(outs, key=lambda x: scores[x[0]])
        if pub_total > 0 and scores[best_nm] < pub_total:
            best_code = extract_python_code_block(strip_thinking(best_r["text"]))
            cegis_msg = (
                "Your previous Python solution failed a public example test.\n"
                f"Failure details:\n{pub_errs[best_nm]}\n\n"
                f"Problem:\n{item['question_content']}\n\n"
                f"Previous code:\n```python\n{best_code}\n```\n\n"
                "Fix the bug carefully and return ONLY the complete corrected Python solution inside one ```python ... ``` block."
            )
            rep = call_openai_chat(
                base_url=base_url, model=model, api_key=api_key,
                messages=[{"role": "user", "content": cegis_msg}],
                max_tokens=min(max_tok, 12288), enable_thinking=True, arm=ARM_PRESETS["T2"], seed=77,
            )
            tot_tokens += rep["tokens"]
            tot_wall += rep["wall_s"]
            rep_pc, _, rep_err = grade_livecodebench_detailed(pub_item, rep["text"], timeout_s=4.0, stop_on_fail=False)
            scores[f"{best_nm}_cegis"] = rep_pc
            if rep_pc > scores[best_nm]:
                outs.append((f"{best_nm}_cegis", rep))
                pub_errs[f"{best_nm}_cegis"] = rep_err

        # Step 3: Differential edge-case voting when >=2 distinct solutions tie at top public score
        top_pub = max(scores[nm] for nm, _ in outs)
        tied = [(nm, r) for nm, r in outs if scores[nm] == top_pub]
        distinct_codes = {extract_python_code_block(strip_thinking(r["text"])).strip() for _, r in tied}
        if len(tied) >= 2 and len(distinct_codes) >= 2:
            # Prefer majority agreement among tied candidates on synthesized edge inputs (stdin problems)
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
                    raw_e = egen["text"]
                    m_e = re.search(r"\[.*\]", raw_e, flags=re.DOTALL)
                    if m_e:
                        parsed_e = json.loads(m_e.group(0))
                        if isinstance(parsed_e, list):
                            edge_inputs = [str(x) for x in parsed_e[:6] if isinstance(x, str) and x.strip()]
                except Exception:
                    edge_inputs = []
                if edge_inputs:
                    # Run each tied candidate on each edge input; award 1 point per consensus match (or clean execution)
                    outputs_by_cand: dict[str, list[str | None]] = {}
                    for nm, r in tied:
                        c_code = extract_python_code_block(strip_thinking(r["text"]))
                        res_list: list[str | None] = []
                        with tempfile.TemporaryDirectory(prefix="lcb_edge_") as td:
                            sp = Path(td) / "sol.py"
                            sp.write_text(c_code, encoding="utf-8")
                            for einp in edge_inputs:
                                try:
                                    pr = subprocess.run(
                                        [sys.executable, str(sp)], input=einp, cwd=td,
                                        capture_output=True, text=True, timeout=2.5,
                                    )
                                    res_list.append(pr.stdout.strip() if pr.returncode == 0 else None)
                                except Exception:
                                    res_list.append(None)
                        outputs_by_cand[nm] = res_list
                    for k_i in range(len(edge_inputs)):
                        vals = [outputs_by_cand[nm][k_i] for nm, _ in tied if outputs_by_cand[nm][k_i] is not None]
                        if not vals:
                            continue
                        # Consensus output (most frequent non-crashing output)
                        best_val = max(set(vals), key=vals.count)
                        if vals.count(best_val) >= 2:
                            for nm, _ in tied:
                                if outputs_by_cand[nm][k_i] == best_val:
                                    scores[nm] += 1

        chosen_nm, chosen_r = max(outs, key=lambda x: scores[x[0]])

    passed, err = grade_suite_item(suite, item, chosen_r["text"])
    return {
        "i": item["i"],
        "task_id": item["task_id"],
        "arm": "apex",
        "chosen": chosen_nm,
        "scores": scores,
        "passed": passed,
        "error": err,
        "tokens": tot_tokens,
        "finish": chosen_r["finish"],
        "wall_s": round(tot_wall, 3),
        "code": extract_python_code_block(strip_thinking(chosen_r["text"])),
        "text": chosen_r["text"][:4000],
    }


def load_completed_indices(jsonl_path: Path) -> dict[int, dict[str, Any]]:
    done: dict[int, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            done[int(obj["i"])] = obj
        except Exception:
            continue
    return done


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
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{suite}__{arm_name}.jsonl"
    done = load_completed_indices(jsonl_path)
    pending = [it for it in items if it["i"] not in done]
    write_lock = threading.Lock()
    print(f"[UPSTREAM] suite={suite} arm={arm_name} total={len(items)} resumed={len(done)} pending={len(pending)} conc={concurrency}", flush=True)

    def _work(item: dict[str, Any]) -> dict[str, Any]:
        if arm_name == "apex":
            return run_single_item_apex_coding(
                suite, item, base_url=base_url, model=model, api_key=api_key,
                max_tokens_override=max_tokens_override,
            )
        spec = ARM_PRESETS[arm_name]
        msgs, think, default_max = build_messages_for_suite(suite, item)
        r = call_openai_chat(
            base_url=base_url, model=model, api_key=api_key,
            messages=msgs, max_tokens=max_tokens_override or default_max,
            enable_thinking=think, arm=spec, seed=42,
        )
        passed, err = grade_suite_item(suite, item, r["text"])
        return {
            "i": item["i"],
            "task_id": item["task_id"],
            "arm": arm_name,
            "T": spec.loop_passes,
            "omega": spec.loop_cd_omega,
            "passed": passed,
            "error": err,
            "tokens": r["tokens"],
            "prompt_tokens": r["prompt_tokens"],
            "finish": r["finish"],
            "wall_s": r["wall_s"],
            "code": extract_python_code_block(strip_thinking(r["text"])) if suite in ("humaneval_direct", "humaneval_think", "livecodebench") else "",
            "text": r["text"][:4000],
        }

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = {ex.submit(_work, it): it for it in pending}
            for fut in as_completed(futs):
                rec = fut.result()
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
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=0, help="Optional max_tokens override")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    max_tok_ov = args.max_tokens if args.max_tokens > 0 else None

    results: dict[str, dict[str, Any]] = {}
    for suite in suites:
        items = load_suite_items(suite, limit=args.limit)
        results[suite] = {}
        for arm in arms:
            # Skip proxy_default on thinking suites unless explicitly requested alone
            results[suite][arm] = run_suite_arm(
                suite, arm, items,
                base_url=args.base_url, model=args.model, api_key=api_key,
                out_dir=args.out, concurrency=args.concurrency,
                max_tokens_override=max_tok_ov,
            )
            (args.out / "summary.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    print("=== UPSTREAM BENCH SUMMARY ===", json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
