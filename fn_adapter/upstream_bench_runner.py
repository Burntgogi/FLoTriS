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
  - Anti-hardcoding CEGIS promotion gate (rejects test-literal lookup tables / memorised outputs)
  - Strict reuse-cache signatures (model / seed / max_tokens / item_ids_sha256) and model-agnostic
    `BackendCapabilities` payload sanitisation (non-looped backends never receive loop fields)
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickletools
import random
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Mapping, Sequence

from ._fast_worker import run_in_worker
from .anti_hardcoding import REJECT_REASON as ANTI_HARDCODING_REJECT_REASON, check_cegis_hardcoding_overfit
from .backend_capabilities import KNOWN_FAMILIES, BackendCapabilities, infer_backend_capabilities, sanitize_chat_payload
from .cross_verify_plugin import extract_python_code_block, split_pytest_functions
from .http_security import safe_urlopen

LCB_V6_PINNED_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024  # 64 MiB cap against zlib bombs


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

# Default generation budget per suite (single source of truth for build_messages_for_suite + cache signatures).
SUITE_DEFAULT_MAX_TOKENS: dict[str, int] = {
    "humaneval_direct": 1024,
    "humaneval_think": 8192,
    "aime2025": 24576,
    "gpqa_diamond": 24576,
    "livecodebench": 24576,
}

# Looped (Qwen 3.8) APEX candidates: (candidate name, reuse arm / preset key, seed). Order = anchor first.
APEX_LOOPED_CANDIDATES: tuple[tuple[str, str, int], ...] = (
    ("A_base", "T2", 42),
    ("B_cd", "T3_cd", 42),
    ("C_div", "C_div", 101),
)


def apex_candidate_plan(caps: BackendCapabilities) -> list[tuple[str, str | None, ArmSpec, int]]:
    """Return `(name, reuse_arm, spec, seed)` APEX candidates for a backend.

    Looped backends keep the exact Qwen 3.8 presets (T2 anchor, T3_cd, C_div). Non-looped backends
    diversify by temperature only (anchor 0.0 / analytical 0.35 / diverse 0.70) so candidates do not
    collapse into duplicates once loop fields are stripped.
    """
    if caps.supports_loop_passes:
        return [(nm, arm, ARM_PRESETS[arm], sd) for nm, arm, sd in APEX_LOOPED_CANDIDATES]
    plan: list[tuple[str, str | None, ArmSpec, int]] = []
    for prof in caps.apex_profiles()[:3]:
        nm = str(prof["name"])
        spec = ArmSpec(nm, None, None, 0.0, float(prof.get("temperature", 0.0)), {})
        plan.append((nm, prof.get("reuse_arm"), spec, int(prof.get("seed", 42))))
    if len(plan) < 3:
        raise ValueError(f"backend {caps.model_family!r} must define >= 3 APEX candidate profiles")
    return plan


def arm_supported_by_backend(spec: ArmSpec, caps: BackendCapabilities) -> tuple[bool, str]:
    """Check that an arm's loop/super/cd settings are meaningful on this backend."""
    if spec.loop_passes is not None and spec.loop_passes > caps.max_loop_passes:
        return False, f"loop_passes={spec.loop_passes} > max_loop_passes={caps.max_loop_passes}"
    if spec.super_scale and not caps.supports_super_scale:
        return False, "super_scale unsupported"
    if spec.loop_cd_omega > 0.0 and not caps.supports_loop_cd_omega:
        return False, "loop_cd_omega unsupported"
    return True, ""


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
        res = run_in_worker(
            {"kind": "py_script", "cwd": td, "script": script, "filename": "eval_item.py"},
            timeout_s=timeout_s,
        )
        status = res.get("status")
        if status == "timeout":
            return False, f"TimeoutExpired ({timeout_s}s)"
        if status == "crashed":
            return False, f"WorkerCrashed (rc={res.get('rc', -1)})"
        if status == "done" and res.get("rc") == 0:
            return True, ""
        return False, ((res.get("stdout") or "") + "\n" + (res.get("stderr") or res.get("error") or "")).strip()[-600:]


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
    """Parse an exact canonical AIME integer in [0, 999]; reject fractions, decimals, commas, and non-integers."""
    s = raw.strip().strip("*").strip("$").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip().strip("$").strip()
    if not re.fullmatch(r"\d{1,3}", s):
        return None
    val = int(s)
    return str(val) if 0 <= val <= 999 else None


_AIME_PHRASE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\s\n]+)(?=\s|$)(?![ \t]*/)",
    flags=re.IGNORECASE,
)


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
    for tok in reversed(_AIME_PHRASE_RE.findall(clean)):
        cleaned_tok = tok.strip("*$").rstrip(".,;!?").strip("*$")
        parsed = _parse_canonical_aime_int(cleaned_tok)
        if parsed is not None:
            return parsed
    tail_lines = [ln.strip() for ln in clean[-200:].splitlines() if ln.strip()]
    for ln in reversed(tail_lines):
        parsed = _parse_canonical_aime_int(ln.rstrip("."))
        if parsed is not None:
            return parsed
    return None


_MC_PHRASE_RE = re.compile(
    r"(?:final\s+answer|answer|choice)\s*(?:is|:)\s*(\*{0,2})(\(?)([A-Da-d])(\)?)(\*{0,2})(?![/\-]\w)\b([^\n]*)",
    flags=re.IGNORECASE,
)


def extract_mc_letter(text: str) -> str | None:
    """Extract multiple-choice letter A/B/C/D from GPQA-Diamond output."""
    clean = strip_thinking(text)
    if not clean:
        return None
    boxed = re.findall(r"\\boxed\{([A-Da-d])\}", clean)
    if boxed:
        return boxed[-1].upper()
    for bold_l, lparen, letter, rparen, bold_r, trailing in reversed(_MC_PHRASE_RE.findall(clean)):
        # Reject lowercase English article/word like "The answer is a complex number"
        if letter.islower() and not (lparen and rparen) and not (bold_l and bold_r):
            if trailing.lstrip() and trailing.lstrip()[0].isalnum():
                continue
        return letter.upper()
    m2 = re.findall(r"(?m)^\s*\(?([A-D])\)?[\.\s]*$", clean[-120:])
    return m2[-1].upper() if m2 else None


def _safe_decompress_zlib(raw: bytes, *, max_bytes: int = LCB_MAX_DECOMPRESSED_BYTES) -> bytes:
    """Decompress a single complete zlib stream with an explicit upper bound (anti zip-bomb)."""
    decomp = zlib.decompressobj()
    out = decomp.decompress(raw, max_bytes + 1)
    if len(out) > max_bytes or decomp.unconsumed_tail:
        raise ValueError(f"compressed payload exceeds {max_bytes} bytes")
    tail = decomp.flush(max_bytes + 1 - len(out))
    if len(out) + len(tail) > max_bytes:
        raise ValueError(f"compressed payload exceeds {max_bytes} bytes")
    if not decomp.eof or decomp.unused_data:
        raise ValueError("incomplete or trailing compressed stream")
    return out + tail


_MARK = object()
LCB_MAX_PICKLE_OPS = 500_000
LCB_MAX_PICKLE_STACK = 10_000
LCB_MAX_PICKLE_MEMO = 100_000
LCB_MAX_OBJECT_DEPTH = 64
LCB_MAX_OBJECT_NODES = 500_000


def _validate_acyclic_primitive(
    root: Any,
    *,
    max_depth: int = LCB_MAX_OBJECT_DEPTH,
    max_nodes: int = LCB_MAX_OBJECT_NODES,
) -> None:
    """Verify the decoded object graph is acyclic, primitive-only, and within depth/node budgets."""
    nodes = 0
    active: set[int] = set()

    def _walk(obj: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise ValueError(f"decoded object graph exceeds {max_nodes} nodes")
        if depth > max_depth:
            raise ValueError(f"decoded object nesting exceeds depth {max_depth}")
        if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
            return
        oid = id(obj)
        if oid in active:
            raise ValueError("cyclic container detected in pickle stream")
        active.add(oid)
        try:
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    _walk(item, depth + 1)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    if not (k is None or isinstance(k, (bool, int, float, str, bytes, tuple))):
                        raise ValueError("non-primitive dict key in pickle stream")
                    _walk(k, depth + 1)
                    _walk(v, depth + 1)
            else:
                raise ValueError(f"disallowed object type in pickle stream: {type(obj).__name__}")
        finally:
            active.remove(oid)

    _walk(root, 0)


def _safe_unpickle_primitive(
    data: bytes,
    *,
    max_ops: int = LCB_MAX_PICKLE_OPS,
    max_stack: int = LCB_MAX_PICKLE_STACK,
    max_memo: int = LCB_MAX_PICKLE_MEMO,
    max_depth: int = LCB_MAX_OBJECT_DEPTH,
    max_nodes: int = LCB_MAX_OBJECT_NODES,
) -> Any:
    """Decode pickle streams containing ONLY inert, acyclic Python primitives/containers.

    Strictly rejects `GLOBAL`, `STACK_GLOBAL`, `REDUCE`, `BUILD`, `NEWOBJ`, `INST`, `OBJ`,
    `EXT*`, and `PERSID` opcodes and enforces bounded ops/stack/memo/depth/node budgets so
    malicious streams can neither execute code nor exhaust CPU/memory via amplification or cycles.
    """
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    stopped = False
    op_count = 0

    def _push(val: Any) -> None:
        if len(stack) >= max_stack:
            raise ValueError(f"pickle stack exceeds {max_stack} entries")
        stack.append(val)

    def _pop() -> Any:
        if not stack:
            raise ValueError("malformed pickle stack underflow")
        val = stack.pop()
        if val is _MARK:
            raise ValueError("unexpected MARK on pickle stack")
        return val

    def _pop_mark() -> list[Any]:
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx] is _MARK:
                items = stack[idx + 1 :]
                del stack[idx:]
                return items
        raise ValueError("missing MARK in pickle stream")

    def _memo_put(key: int, val: Any) -> None:
        if key not in memo and len(memo) >= max_memo:
            raise ValueError(f"pickle memo exceeds {max_memo} entries")
        memo[key] = val

    for op, arg, _pos in pickletools.genops(data):
        op_count += 1
        if op_count > max_ops:
            raise ValueError(f"pickle stream exceeds {max_ops} operations")
        name = op.name
        if name in ("PROTO", "FRAME"):
            continue
        elif name == "STOP":
            stopped = True
            break
        elif name == "MARK":
            _push(_MARK)
        elif name == "POP":
            if not stack:
                raise ValueError("malformed pickle stack underflow")
            stack.pop()
        elif name == "POP_MARK":
            _pop_mark()
        elif name == "DUP":
            if not stack or stack[-1] is _MARK:
                raise ValueError("malformed DUP on pickle stack")
            _push(stack[-1])
        elif name == "NONE":
            _push(None)
        elif name == "NEWTRUE":
            _push(True)
        elif name == "NEWFALSE":
            _push(False)
        elif name in (
            "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4",
            "FLOAT", "BINFLOAT",
            "STRING", "BINSTRING", "SHORT_BINSTRING",
            "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8",
            "BYTES", "BINBYTES", "SHORT_BINBYTES", "BINBYTES8",
        ):
            _push(arg)
        elif name == "EMPTY_LIST":
            _push([])
        elif name == "LIST":
            _push(_pop_mark())
        elif name == "APPEND":
            val = _pop()
            if not stack or not isinstance(stack[-1], list):
                raise ValueError("APPEND target is not list")
            stack[-1].append(val)
        elif name == "APPENDS":
            items = _pop_mark()
            if not stack or not isinstance(stack[-1], list):
                raise ValueError("APPENDS target is not list")
            stack[-1].extend(items)
        elif name == "EMPTY_TUPLE":
            _push(())
        elif name == "TUPLE":
            _push(tuple(_pop_mark()))
        elif name == "TUPLE1":
            a = _pop()
            _push((a,))
        elif name == "TUPLE2":
            b = _pop()
            a = _pop()
            _push((a, b))
        elif name == "TUPLE3":
            c = _pop()
            b = _pop()
            a = _pop()
            _push((a, b, c))
        elif name == "EMPTY_DICT":
            _push({})
        elif name == "DICT":
            items = _pop_mark()
            if len(items) % 2 != 0:
                raise ValueError("odd key/value count in DICT")
            d: dict[Any, Any] = {}
            for i in range(0, len(items), 2):
                dk = items[i]
                if not (dk is None or isinstance(dk, (bool, int, float, str, bytes))):
                    raise ValueError("non-primitive dict key in pickle stream")
                d[dk] = items[i + 1]
            _push(d)
        elif name == "SETITEM":
            v = _pop()
            k = _pop()
            if not stack or not isinstance(stack[-1], dict):
                raise ValueError("SETITEM target is not dict")
            if not (k is None or isinstance(k, (bool, int, float, str, bytes))):
                raise ValueError("non-primitive dict key in pickle stream")
            stack[-1][k] = v
        elif name == "SETITEMS":
            items = _pop_mark()
            if len(items) % 2 != 0 or not stack or not isinstance(stack[-1], dict):
                raise ValueError("invalid SETITEMS")
            for i in range(0, len(items), 2):
                dk = items[i]
                if not (dk is None or isinstance(dk, (bool, int, float, str, bytes))):
                    raise ValueError("non-primitive dict key in pickle stream")
                stack[-1][dk] = items[i + 1]
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if not stack or stack[-1] is _MARK:
                raise ValueError("malformed PUT on pickle stack")
            _memo_put(int(arg), stack[-1])
        elif name == "MEMOIZE":
            if not stack or stack[-1] is _MARK:
                raise ValueError("malformed MEMOIZE on pickle stack")
            _memo_put(len(memo), stack[-1])
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            k = int(arg)
            if k not in memo:
                raise ValueError(f"unknown pickle memo key: {k}")
            _push(memo[k])
        else:
            raise ValueError(f"disallowed pickle opcode: {name}")

    if not stopped or len(stack) != 1 or stack[0] is _MARK:
        raise ValueError("malformed pickle stream")
    result = stack[0]
    _validate_acyclic_primitive(result, max_depth=max_depth, max_nodes=max_nodes)
    return result


def _is_valid_lcb_test_list(obj: Any) -> bool:
    return isinstance(obj, list) and all(
        isinstance(x, dict) and all(isinstance(k, str) for k in x) for x in obj
    )


def _decode_lcb_tests_checked(raw: Any) -> tuple[list[dict[str, Any]], bool]:
    """Decode LiveCodeBench test payload without executing arbitrary pickle opcodes.

    Returns `(tests, decode_ok)` so corrupted or unsafe payloads never pass silently.
    """
    if raw is None or raw == "" or raw == []:
        return [], True
    if isinstance(raw, list):
        return (raw, True) if _is_valid_lcb_test_list(raw) else ([], False)
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s == "[]":
            return [], True
        if s.startswith("["):
            try:
                obj = json.loads(s)
                return (obj, True) if _is_valid_lcb_test_list(obj) else ([], False)
            except Exception:
                return [], False
        try:
            dec = _safe_decompress_zlib(base64.b64decode(s))
            if dec.startswith(b"["):
                obj = json.loads(dec.decode("utf-8"))
                return (obj, True) if _is_valid_lcb_test_list(obj) else ([], False)
            obj = _safe_unpickle_primitive(dec)
            if isinstance(obj, str):
                obj = json.loads(obj)
            if _is_valid_lcb_test_list(obj):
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
    if type(expected) is int:
        return type(got) is int and got == expected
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
    """Grade one LiveCodeBench submission with persistent isolated worker and parent-side verification."""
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
    code_key = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]

    def _record_fail(idx: int, err: str, inp: str, exp_s: str, obs: str) -> bool:
        nonlocal first_err, first_fail_case
        if not first_err:
            first_err = err
            first_fail_case = {"index": str(idx), "input": inp[:600], "expected": exp_s[:400], "observed": obs[:400]}
        return stop_on_fail

    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        for idx, tc in enumerate(tests):
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            ttype = str(tc.get("testtype", "stdin")).lower()
            if ttype == "functional" and not func_name:
                if not first_err:
                    first_err = f"infra_error:missing_func_name on test {idx}"
                if stop_on_fail:
                    break
                continue

            if ttype == "functional":
                res = run_in_worker(
                    {"kind": "lcb_functional", "cwd": td, "code": code, "code_key": code_key, "func_name": func_name, "input": inp},
                    timeout_s=timeout_s,
                )
            else:
                res = run_in_worker(
                    {"kind": "lcb_stdin", "cwd": td, "code": code, "code_key": code_key, "stdin": inp, "filename": "solution.py"},
                    timeout_s=timeout_s,
                )

            status = res.get("status")
            if status == "timeout":
                if _record_fail(idx, f"timeout on test {idx}", inp, exp, f"timeout on test {idx}"):
                    break
                continue
            if status == "no_result_file" or (status == "crashed" and ttype == "functional"):
                if _record_fail(idx, f"no_result_file on test {idx} (possible early exit)", inp, exp, f"no_result_file on test {idx} (possible early exit)"):
                    break
                continue
            if status == "crashed":
                rc = res.get("rc", -1)
                if _record_fail(idx, f"rc={rc} on test {idx}: worker crashed", inp, exp, f"rc={rc}"):
                    break
                continue

            rc = int(res.get("rc", 1))
            if rc != 0:
                tail = (res.get("stderr") or res.get("stdout") or res.get("error") or "")[-300:]
                err = f"rc={rc} on test {idx}: {tail}"
                if _record_fail(idx, err, inp, exp, err):
                    break
                continue

            if ttype == "functional":
                try:
                    res_obj = json.loads(res["result_json"])
                    expected_val = json.loads(exp)
                except Exception as exc:
                    err = f"result_parse_error on test {idx}: {exc}"
                    if _record_fail(idx, err, inp, exp, err):
                        break
                    continue
                if not (res_obj.get("ok") is True and _values_match(res_obj.get("value"), expected_val)):
                    got_repr = repr(res_obj.get("value"))[:120]
                    err = f"mismatch on test {idx}: got={got_repr} want={repr(expected_val)[:120]}"
                    if _record_fail(idx, err, inp, exp, got_repr):
                        break
                    continue
            else:
                got = "\n".join(ln.rstrip() for ln in (res.get("stdout") or "").strip().splitlines())
                want = "\n".join(ln.rstrip() for ln in exp.splitlines())
                if got != want and not _float_tokens_match(got, want):
                    err = f"mismatch on test {idx}: got={got[:120]!r} want={want[:120]!r}"
                    if _record_fail(idx, err, inp, want, got):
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
    caps: BackendCapabilities | None = None,
) -> dict[str, Any]:
    """POST one chat completion; fields/headers unsupported by the backend (`caps`, inferred from
    `model` when omitted) are stripped so non-looped servers never see `loop_passes` & co."""
    caps = caps or infer_backend_capabilities(model)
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

    body, arm_headers = sanitize_chat_payload(body, caps, headers=arm.headers)
    hdr = {"Content-Type": "application/json", **arm_headers}
    if api_key:
        hdr["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=hdr,
        method="POST",
    )
    t0 = time.monotonic()
    with safe_urlopen(req, timeout=timeout_s) as resp:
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
            revision=LCB_V6_PINNED_REVISION,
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
        return [{"role": "user", "content": msg}], False, SUITE_DEFAULT_MAX_TOKENS[suite]
    if suite == "humaneval_think":
        msg = (
            "Complete the following Python function strictly according to its docstring. "
            "Return the complete function inside a single ```python ... ``` code block.\n\n"
            f"```python\n{item['prompt']}\n```"
        )
        return [{"role": "user", "content": msg}], True, SUITE_DEFAULT_MAX_TOKENS[suite]
    if suite == "aime2025":
        msg = (
            "Solve the following math competition problem step by step. "
            "Put your final integer answer inside \\boxed{...}.\n\n"
            f"{item['problem']}"
        )
        return [{"role": "user", "content": msg}], True, SUITE_DEFAULT_MAX_TOKENS[suite]
    if suite == "gpqa_diamond":
        msg = (
            "Answer the following multiple-choice science question carefully. "
            "Put ONLY the single final letter (A, B, C, or D) inside \\boxed{...}.\n\n"
            f"{item['question']}\n\n{item['choices_text']}"
        )
        return [{"role": "user", "content": msg}], True, SUITE_DEFAULT_MAX_TOKENS[suite]
    if suite == "livecodebench":
        starter = f"\n\nStarter code:\n```python\n{item['starter_code']}\n```" if item.get("starter_code") else ""
        msg = (
            "Solve the following competitive programming problem in Python 3. "
            "Return ONLY the complete solution inside a single ```python ... ``` code block.\n\n"
            f"{item['question_content']}{starter}"
        )
        return [{"role": "user", "content": msg}], True, SUITE_DEFAULT_MAX_TOKENS[suite]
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


CACHE_SIGNATURE_FIELDS: tuple[str, ...] = (
    "suite", "model", "seed", "max_tokens", "lcb_sample", "item_ids_sha256", "runner_sha256",
)
# Fields that must match for a cached LLM output to be reusable under `strict_reuse_hash=True`.
# `runner_sha256` is included: the runner owns the prompt templates and arm presets (loop_passes,
# super_scale, temperature, ...), so any runner change can change what the model would generate and
# must invalidate stale cache records. `strict_reuse_hash=False` is the explicit opt-out.
STRICT_REUSE_FIELDS: tuple[str, ...] = (
    "suite", "model", "seed", "max_tokens", "lcb_sample", "item_ids_sha256", "runner_sha256",
)


def compute_item_ids_sha256(items: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256("\n".join(str(it["task_id"]) for it in items).encode("utf-8")).hexdigest()


def compute_runner_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def effective_max_tokens(suite: str, max_tokens_override: int | None) -> int:
    if max_tokens_override:
        return int(max_tokens_override)
    if suite not in SUITE_DEFAULT_MAX_TOKENS:
        raise ValueError(f"Unknown suite: {suite}")
    return SUITE_DEFAULT_MAX_TOKENS[suite]


def build_cache_meta(
    *,
    suite: str,
    model: str,
    seed: int,
    max_tokens: int,
    lcb_sample: str,
    item_ids_sha256: str,
    runner_sha256: str,
) -> dict[str, Any]:
    """Canonical cache identity for one (suite, run configuration)."""
    return {
        "suite": str(suite),
        "model": str(model),
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "lcb_sample": str(lcb_sample) if suite == "livecodebench" else "default",
        "item_ids_sha256": str(item_ids_sha256),
        "runner_sha256": str(runner_sha256),
    }


def compute_cache_signature(meta: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over `CACHE_SIGNATURE_FIELDS` (canonical JSON, sorted keys)."""
    missing = [k for k in CACHE_SIGNATURE_FIELDS if k not in meta]
    if missing:
        raise ValueError(f"cache meta missing fields: {missing}")
    canon = {k: meta[k] for k in CACHE_SIGNATURE_FIELDS}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _reuse_mismatch(expected: Mapping[str, Any], got: Mapping[str, Any]) -> list[str]:
    """Strict fields that differ (a field absent from `got` counts as a mismatch: unverifiable)."""
    bad: list[str] = []
    for k in STRICT_REUSE_FIELDS:
        if k not in got:
            bad.append(f"{k}:missing")
        elif got[k] != expected[k]:
            bad.append(k)
    return bad


def _classify_cached_record(
    obj: Mapping[str, Any],
    expected_meta: Mapping[str, Any],
    expected_sig: str,
    manifest: Mapping[str, Any] | None,
) -> tuple[bool, str]:
    sig = obj.get("cache_signature")
    meta = obj.get("cache_meta")
    if isinstance(meta, Mapping):
        if sig is not None:
            try:
                recomputed = compute_cache_signature(meta)
            except ValueError:
                return False, "cache_meta_incomplete"
            if recomputed != sig:
                return False, "signature_corrupt"
        if sig == expected_sig:
            return True, "signature_match"
        bad = _reuse_mismatch(expected_meta, meta)
        if bad:
            return False, "mismatch:" + ",".join(bad)
        # Only reachable for a record that carries `cache_meta` but no `cache_signature`: every
        # strict field (including `runner_sha256`) matched, so the record is verifiably current.
        return True, "meta_match"
    if sig is not None:
        return (True, "signature_match") if sig == expected_sig else (False, "signature_mismatch_no_meta")
    # Legacy record (pre-signature): fall back to the reuse dir manifest metadata.
    if manifest is None:
        return False, "legacy_no_manifest"
    legacy = {
        "suite": manifest.get("suite"),
        "model": manifest.get("model"),
        "seed": manifest.get("seed"),
        "lcb_sample": manifest.get("lcb_sample"),
        "item_ids_sha256": manifest.get("item_ids_sha256"),
        "runner_sha256": manifest.get("runner_sha256"),
    }
    if "max_tokens" in manifest:
        legacy["max_tokens"] = manifest.get("max_tokens")
    legacy = {k: v for k, v in legacy.items() if v is not None}
    bad = _reuse_mismatch(expected_meta, legacy)
    if bad:
        return False, "legacy_manifest_mismatch:" + ",".join(bad)
    return True, "legacy_manifest_match"


def _load_reuse_cache_checked(
    reuse_dir: Path,
    suite: str,
    arm_name: str,
    *,
    expected_meta: Mapping[str, Any] | None,
    strict_reuse_hash: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load reusable records keyed by `task_id` plus accept/reject statistics.

    With `expected_meta` and `strict_reuse_hash=True`, a record is reused ONLY when its
    `cache_signature` matches, or its `cache_meta` (or, for legacy records, the reuse dir manifest)
    matches the current run's suite/model/seed/max_tokens/lcb_sample/item_ids_sha256/runner_sha256
    (a runner change can change prompts/presets, so runner drift is never reused). Anything stale
    or unverifiable is skipped (never silently reused). `strict_reuse_hash=False` restores the legacy
    reuse-everything behaviour but still reports mismatches.
    """
    p = reuse_dir / f"{suite}__{arm_name}.jsonl"
    out: dict[str, dict[str, Any]] = {}
    stats: dict[str, Any] = {"accepted": 0, "rejected": 0, "reasons": {}}
    if not p.exists():
        return out, stats
    expected_sig = compute_cache_signature(expected_meta) if expected_meta is not None else ""
    manifest: dict[str, Any] | None = None
    mpath = reuse_dir / f"manifest__{suite}.json"
    if expected_meta is not None and mpath.exists():
        try:
            loaded = json.loads(mpath.read_text(encoding="utf-8"))
            manifest = loaded if isinstance(loaded, dict) else None
        except ValueError:
            manifest = None
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        tid = str(obj.get("task_id") or "")
        code = str(obj.get("code") or "")
        if not (tid and code.strip()):
            continue
        if expected_meta is None:
            out[tid] = obj
            stats["accepted"] += 1
            continue
        ok, why = _classify_cached_record(obj, expected_meta, expected_sig, manifest)
        stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
        if ok or not strict_reuse_hash:
            out[tid] = obj
            stats["accepted"] += 1
        else:
            stats["rejected"] += 1
    return out, stats


def _load_reuse_cache(
    reuse_dir: Path,
    suite: str,
    arm_name: str,
    *,
    expected_meta: Mapping[str, Any] | None = None,
    strict_reuse_hash: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load prior completed records keyed by `task_id` for zero-cost APEX A/B candidate reuse.

    Without `expected_meta` this keeps the legacy unchecked behaviour; see `_load_reuse_cache_checked`.
    """
    cache, _ = _load_reuse_cache_checked(
        reuse_dir, suite, arm_name, expected_meta=expected_meta, strict_reuse_hash=strict_reuse_hash
    )
    return cache


def run_single_item_apex_coding(
    suite: str,
    item: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens_override: int | None = None,
    reuse_caches: Mapping[str, Mapping[str, dict[str, Any]]] | None = None,
    caps: BackendCapabilities | None = None,
    anti_hardcoding: bool = True,
) -> dict[str, Any]:
    """Zero-leakage 3-candidate APEX verification for standalone coding items (HumanEval+ / LiveCodeBench)."""
    if suite not in _CODING_SUITES:
        raise ValueError(f"APEX arm is only supported on coding suites {sorted(_CODING_SUITES)}, got {suite!r}")

    caps = caps or infer_backend_capabilities(model)
    msgs, think, default_max = build_messages_for_suite(suite, item)
    max_tok = max_tokens_override or default_max
    cands = apex_candidate_plan(caps)
    outs: list[tuple[str, dict[str, Any], bool]] = []
    tot_tokens = 0
    tot_wall = 0.0
    tid = str(item["task_id"])

    for nm, arm_key, spec, sd in cands:
        cached = (reuse_caches or {}).get(arm_key, {}).get(tid) if arm_key else None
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
                messages=msgs, max_tokens=max_tok, enable_thinking=think, arm=spec, seed=sd, caps=caps,
            )
            tot_tokens += r["tokens"]
            tot_wall += r["wall_s"]
            outs.append((nm, r, False))

    selector_reason = "anchor_default"
    pub_scores: dict[str, int] = {}
    cegis_meta: dict[str, Any] = {"attempted": False}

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
            max_tokens=1536, enable_thinking=False, arm=ARM_PRESETS["T2"], seed=42, caps=caps,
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
                max_tokens=min(max_tok, 12288), enable_thinking=True, arm=ARM_PRESETS["T2"], seed=77, caps=caps,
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
            pareto_ok = zero_reg and rep_pc > scores[best_nm]
            cegis_meta = {"attempted": True, "base": best_nm, "pareto_ok": pareto_ok}
            # Anti-hardcoding gate: reject repairs that memorise the failing public examples
            # (e.g. `special = {3: (2, 7), 16: (11, 68), ...}` lookup tables).
            if pareto_ok and anti_hardcoding:
                failing_pub = [
                    {"input": str(tc.get("input", "")), "expected": str(tc.get("output", ""))}
                    for k, tc in enumerate(pub_tests) if k < len(best_mask) and not best_mask[k]
                ] or [{"input": fail_case.get("input", ""), "expected": fail_case.get("expected", "")}]
                verdict = check_cegis_hardcoding_overfit(
                    {"solution.py": best_code},
                    {"solution.py": extract_python_code_block(strip_thinking(rep_resp["text"]))},
                    failing_pub,
                )
                cegis_meta["anti_hardcoding"] = verdict.to_dict()
                if verdict.flagged:
                    pareto_ok = False
                    cegis_meta["reason"] = ANTI_HARDCODING_REJECT_REASON
            if pareto_ok:
                scores[cegis_nm] = rep_pc
                outs.append((cegis_nm, rep_resp, False))
                selector_reason = "strict_pareto_cegis_promoted"
                cegis_meta["reason"] = "strict_pareto_cegis_promoted"
            else:
                scores[cegis_nm] = -1  # recorded as rejected
                cegis_meta.setdefault("reason", "rejected_pareto_gate")
            cegis_meta["promoted"] = pareto_ok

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
                    max_tokens=1024, enable_thinking=False, arm=ARM_PRESETS["T2"], seed=42, caps=caps,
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
                        ckey = hashlib.sha256(c_code.encode("utf-8")).hexdigest()[:16]
                        res_list: list[str | None] = []
                        with tempfile.TemporaryDirectory(prefix="lcb_edge_") as td:
                            for einp in edge_inputs:
                                pr = run_in_worker(
                                    {"kind": "lcb_stdin", "cwd": td, "code": c_code, "code_key": ckey, "stdin": einp, "filename": "sol.py"},
                                    timeout_s=4.0,
                                )
                                res_list.append(
                                    (pr.get("stdout") or "").strip()
                                    if pr.get("status") == "done" and pr.get("rc") == 0
                                    else None
                                )
                        outputs_by_cand[nm] = res_list
                    for k_i in range(len(edge_inputs)):
                        vals = [outputs_by_cand[nm][k_i] for nm, _, _ in unique_tied if outputs_by_cand[nm][k_i] is not None]
                        if not vals:
                            continue
                        mc = Counter(vals).most_common(2)
                        best_val, best_cnt = mc[0]
                        is_unique_majority = best_cnt >= 2 and (len(mc) == 1 or best_cnt > mc[1][1])
                        if is_unique_majority:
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
        "backend_family": caps.model_family,
        "chosen": chosen_nm,
        "selector_reason": selector_reason,
        "scores": scores,
        "cegis": cegis_meta,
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
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Lock suite item_ids_sha256 in out_dir/manifest__<suite>.json to prevent silent cross-split resumption.

    When `max_tokens` is known, the manifest also records the deterministic `cache_signature` used by
    strict reuse-cache validation. Returns the effective (existing or newly written) manifest.
    """
    ids = [str(it["task_id"]) for it in items]
    ids_hash = compute_item_ids_sha256(items)
    runner_hash = compute_runner_sha256()
    mpath = out_dir / f"manifest__{suite}.json"
    cur: dict[str, Any] = {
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
    if max_tokens is not None:
        meta = build_cache_meta(
            suite=suite, model=model, seed=seed, max_tokens=int(max_tokens), lcb_sample=lcb_sample,
            item_ids_sha256=ids_hash, runner_sha256=runner_hash,
        )
        cur["max_tokens"] = int(max_tokens)
        cur["cache_signature"] = compute_cache_signature(meta)
    if mpath.exists():
        prev = json.loads(mpath.read_text(encoding="utf-8"))
        if prev.get("item_ids_sha256") != ids_hash:
            raise ValueError(
                f"Manifest mismatch in {mpath}: previous item_ids_sha256={prev.get('item_ids_sha256')} "
                f"(first={prev.get('first_10_ids', [])[:3]}) != current {ids_hash} (first={ids[:3]}). "
                "Refusing to mix incompatible runs in the same --out directory."
            )
        drift = [k for k in ("model", "seed", "max_tokens") if k in prev and k in cur and prev[k] != cur[k]]
        if drift:
            print(
                f"[UPSTREAM][WARN] {mpath.name}: this run differs from the manifest on {drift}; per-record "
                "cache_signature fields keep provenance unambiguous.",
                flush=True,
            )
        return prev
    mpath.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    return cur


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
    strict_reuse_hash: bool = True,
    backend_caps: BackendCapabilities | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    caps = backend_caps or infer_backend_capabilities(model)
    max_tok_eff = effective_max_tokens(suite, max_tokens_override)
    cache_meta = build_cache_meta(
        suite=suite, model=model, seed=seed, max_tokens=max_tok_eff, lcb_sample=lcb_sample,
        item_ids_sha256=compute_item_ids_sha256(items), runner_sha256=compute_runner_sha256(),
    )
    cache_sig = compute_cache_signature(cache_meta)
    _validate_or_write_manifest(
        out_dir, suite, items, lcb_sample=lcb_sample, seed=seed, base_url=base_url, model=model, max_tokens=max_tok_eff
    )
    jsonl_path = out_dir / f"{suite}__{arm_name}.jsonl"
    done = load_completed_indices(jsonl_path, expected_items=items)
    _ensure_trailing_newline(jsonl_path)
    pending = [it for it in items if it["i"] not in done]
    write_lock = threading.Lock()

    reuse_caches: dict[str, dict[str, dict[str, Any]]] = {}
    reuse_stats: dict[str, dict[str, Any]] = {}
    if arm_name == "apex":
        rdir = reuse_dir or out_dir
        reuse_arms = [rk for _nm, rk, _spec, _sd in apex_candidate_plan(caps) if rk]
        for rk in reuse_arms:
            c, st = _load_reuse_cache_checked(
                rdir, suite, rk, expected_meta=cache_meta, strict_reuse_hash=strict_reuse_hash
            )
            reuse_stats[rk] = st
            if c:
                reuse_caches[rk] = c

    print(
        f"[UPSTREAM] suite={suite} arm={arm_name} total={len(items)} resumed={len(done)} pending={len(pending)} "
        f"conc={concurrency} backend={caps.model_family} reuse={ {k: len(v) for k, v in reuse_caches.items()} }",
        flush=True,
    )
    for rk, st in reuse_stats.items():
        if st["accepted"] or st["rejected"]:
            print(
                f"[UPSTREAM][REUSE] arm={rk} accepted={st['accepted']} rejected={st['rejected']} "
                f"reasons={st['reasons']} strict={strict_reuse_hash}",
                flush=True,
            )

    def _work(item: dict[str, Any]) -> dict[str, Any]:
        if arm_name == "apex":
            rec = run_single_item_apex_coding(
                suite, item, base_url=base_url, model=model, api_key=api_key,
                max_tokens_override=max_tokens_override,
                reuse_caches=reuse_caches,
                caps=caps,
            )
            rec["cache_signature"] = cache_sig
            rec["cache_meta"] = dict(cache_meta)
            return rec
        spec = ARM_PRESETS[arm_name]
        msgs, think, default_max = build_messages_for_suite(suite, item)
        r = call_openai_chat(
            base_url=base_url, model=model, api_key=api_key,
            messages=msgs, max_tokens=max_tokens_override or default_max,
            enable_thinking=think, arm=spec, seed=seed, caps=caps,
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
            "backend_family": caps.model_family,
            "cache_signature": cache_sig,
            "cache_meta": dict(cache_meta),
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
    length_caps = sum(1 for r in ordered if r.get("finish") == "length")
    return {
        "suite": suite,
        "arm": arm_name,
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "mean_tokens": round(tot_tok / max(1, n), 1),
        "total_wall_s": round(tot_wall, 1),
        "mean_tok_s": round(tot_tok / max(tot_wall, 1e-6), 1),
        "length_caps": length_caps,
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
    ap.add_argument("--no-strict-reuse-hash", action="store_true",
                    help="Reuse cached APEX candidates even when cache_signature/model/seed/max_tokens/item ids mismatch (NOT recommended)")
    ap.add_argument("--backend-family", default="auto", choices=("auto", *KNOWN_FAMILIES),
                    help="Backend capability family (default auto: infer from --model)")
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

    caps = infer_backend_capabilities(args.model, explicit={"model_family": args.backend_family})
    for a in arms:
        if a != "apex":
            ok, why = arm_supported_by_backend(ARM_PRESETS[a], caps)
            if not ok:
                raise ValueError(
                    f"Arm {a!r} is not meaningful on backend family {caps.model_family!r} ({why}); "
                    "use T1/proxy_default/apex or pass --backend-family explicitly."
                )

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
                strict_reuse_hash=not args.no_strict_reuse_hash,
                backend_caps=caps,
            )
            (args.out / "summary.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    print("=== UPSTREAM BENCH SUMMARY ===", json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
