"""Method 1: Zero-Leakage Dual-Candidate Spec-Property Cross-Verification Plugin (CodeT-Lite).

Uses Strata's 0ms per-request `super_scale` switching (0 extra VRAM, 0 model reload) to harness the
proven 15/16 (93.8%) capability union of Base (`s=0.0`) + Lightweight Super Adapter (`s=1.0`) WITHOUT
ever seeing hidden tests:
  1. Generate Candidate A (`T=2, s=0.0` — zero-regression anchor) and Candidate B (`T=2, s=1.0` — diverse solver).
  2. Strict public-pass dominance: if only one candidate passes public tests (`public_ok`), pick it immediately.
  3. If both pass public tests with distinct diffs (`diff_sha256` differs), prompt the model ONCE with ONLY
     `docs/spec.md` + initial skeleton + `tests/test_public.py` (NEVER showing either candidate patch -> zero
     confirmation bias!) to synthesize 8–12 independent pytest edge-case/invariant tests.
  4. Execute every generated test function independently against Candidate A and Candidate B in sandboxed pytest.
  5. CodeT Validity Filter: retain only tests passed by AT LEAST ONE candidate (automatically filtering out
     hallucinated/invalid generated assertions).
  6. Anti-Regression Selection Invariant: switch to Candidate B iff `valid_pass_B > valid_pass_A` (strictly
     better on independent spec tests); otherwise retain the zero-regression anchor Candidate A.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ._fast_worker import run_in_worker
from .anti_hardcoding import REJECT_REASON as ANTI_HARDCODING_REJECT_REASON
from .anti_hardcoding import AntiHardcodingVerdict, check_cegis_hardcoding_overfit
from .backend_capabilities import BackendCapabilities, infer_backend_capabilities, sanitize_chat_payload
from .http_security import safe_urlopen
from .bench_realistic import PUBLIC, RealisticTask, _run_real_pytest, _source

SPEC_TEST_GEN_PROMPT = """You are an independent QA engineer writing edge-case pytest tests strictly from `docs/spec.md`.
You have NOT seen the implementation. Write a single Python pytest file containing 8 to 12 small, fast, independent
`def test_...():` functions that thoroughly test:
  - Boundary conditions (empty inputs, single element, zero/negative values, exact thresholds)
  - Tie-breaking, ordering, and determinism rules stated in docs/spec.md
  - State invariants (rollback, delete/merge, compaction, overflow, error handling)
  - Small-to-medium stress consistency checks (e.g. against brute-force oracle for small N)

Rules:
  - Use ONLY Python standard library + the exact imports shown in `tests/test_public.py`.
  - Every test MUST be fast (< 0.5s) and strictly faithful to `docs/spec.md` (do not invent unspecified behavior).
  - Return ONLY a single ```python ... ``` code block containing the complete test file.
"""

METAMORPHIC_PROPERTY_TEST_PROMPT = """You are a formal-methods & compiler-fuzzing engineer writing property-based and metamorphic pytest tests strictly from `docs/spec.md`.
You have NOT seen the implementation. DO NOT just write trivial hardcoded examples — instead write 6 to 10 fast, deterministic (`random.Random(0)`) `def test_prop_...():` functions that catch subtle edge-case bugs via:
  1. Direct Postcondition & Canonical-Form Oracles: verify mathematical/structural invariants of every returned value (e.g., canonical reduced form, exact residual A*x == b, tree/heap/graph structural invariants, conservation laws, exact type/ordering/tie-breaking contracts) across 20-40 seeded random inputs.
  2. Small-N Brute-Force Reference Oracles: write a tiny 5-15 line naive/exhaustive reference inside the test and assert exact agreement with the target implementation across 25-40 seeded random inputs (including degenerate, empty, single-element, negative, duplicate, singular, zero, and boundary cases).
  3. Metamorphic & Round-Trip Identities: decode(encode(x)) == x, invariance under valid row/permutation/scaling transforms, rollback exact restoration, idempotence, monotonicity.
  4. Strict Error & Boundary Contracts: verify every error condition, sentinel return value, and exact boundary threshold explicitly documented in `docs/spec.md`.

Rules:
  - Use ONLY Python standard library (`random`, `fractions`, `itertools`, `math`, `decimal`, `collections`, etc.) + the exact imports shown in `tests/test_public.py`.
  - NEVER invent behavior not explicitly specified in `docs/spec.md`.
  - Keep every test fast (< 0.5s) and self-contained.
  - Return ONLY a single ```python ... ``` code block containing the complete test file.
"""

DIFFERENTIAL_TEST_GEN_PROMPT = """You are a formal-verification differential testing engineer.
Two anonymous candidate implementations (`Implementation 1` and `Implementation 2`) both passed the basic public test suite, but differ on the lines shown in the unified diff below.

Your job: strictly according to `docs/spec.md` (the sole ground truth!), write 6 to 10 small, fast, independent `def test_diff_...():` pytest functions specifically targeting the EXACT edge cases, tie-breaking rules, or corner inputs where Implementation 1 and Implementation 2 behave differently.

Rules:
  - Rely STRICTLY on `docs/spec.md` to determine the expected behavior — never guess beyond the spec.
  - Use ONLY Python standard library + the exact imports shown in `tests/test_public.py`.
  - Every test MUST be fast (< 0.5s) and self-contained.
  - Return ONLY a single ```python ... ``` code block containing the complete test file.
"""

CEGIS_REPAIR_SYSTEM_PROMPT = """You are a surgical Counterexample-Guided Inductive Synthesis (CEGIS) debugger.
You are given:
  1. `docs/spec.md` (the sole ground truth specification)
  2. The current Python implementation in `src/` (which already passes `tests/test_public.py`)
  3. One or more independently generated spec/property tests that FAILED on the current implementation, with exact pytest tracebacks.

Carefully check EACH failing test strictly against `docs/spec.md`:
  - If a failing test contradicts `docs/spec.md` (i.e. the test itself is wrong/hallucinated), IGNORE that test.
  - If one or more failing tests expose a REAL bug or edge-case violation in `src/` according to `docs/spec.md`, fix ONLY the real bug(s) in `src/` while keeping all existing passing behavior intact.

Output format:
  - If NO real bug exists in `src/` (all failing tests contradict `docs/spec.md`), output ONLY: `NO_BUG`
  - Otherwise, output ONLY a single JSON object (optionally inside ```json ... ```) mapping each modified relative path (e.g. `"src/foo.py"`) to its COMPLETE corrected file content:
    `{"files": {"src/foo.py": "...complete file source..."}}`
"""


def _strip_think_segment(text: str) -> str:
    """Drop `<think>...</think>` reasoning: keep the post-`</think>` answer, or (unclosed `<think>` from token
    truncation) only the prefix before `<think>`. Same rule as `strip_thinking` / `extract_js_code_block`."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return text.split("<think>", 1)[0]
    return text


DEFAULT_CEGIS_MAX_TOKENS = 12288
"""CEGIS repair token budget: thinking backends spend thousands of tokens in `<think>` before the code."""


def extract_python_code_block(text: str) -> str:
    """Extract ```python ... ``` block, gracefully handling unclosed fences from token truncation.

    `<think>...</think>` reasoning is stripped FIRST so draft code fences inside the thinking segment are
    never selected (and raw, fence-less answers never carry the reasoning prose into the parsed module).
    """
    text = _strip_think_segment(text or "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def split_pytest_functions(test_source: str) -> list[tuple[str, str]]:
    """Parse a generated pytest module into isolated `(test_name, standalone_module_source)` pairs.

    Preserves all top-level imports, constants, decorators, and helper functions/classes while isolating
    each `def test_*`. Progressively trims truncated tails in O(syntax_errors) passes.
    """
    tree = None
    lines = test_source.splitlines(keepends=True)
    cut = len(lines)
    while cut > 0:
        candidate = "".join(lines[:cut])
        try:
            tree = ast.parse(candidate)
            lines = lines[:cut]
            break
        except SyntaxError as exc:
            lineno = getattr(exc, "lineno", None)
            if isinstance(lineno, int) and 1 <= lineno < cut:
                cut = lineno - 1
            else:
                cut -= 1
    if tree is None:
        return []

    def _seg(node: ast.AST) -> str:
        decs = getattr(node, "decorator_list", ())
        start_line = min([getattr(node, "lineno", 1), *(getattr(d, "lineno", 1) for d in decs)])
        s = max(0, start_line - 1)
        e = getattr(node, "end_lineno", s + 1)
        return "".join(lines[s:e])

    preamble: list[str] = []
    tests: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            tests.append((node.name, _seg(node)))
        else:
            preamble.append(_seg(node))

    prefix = "\n".join(preamble).strip()
    out: list[tuple[str, str]] = []
    for name, body in tests:
        mod = (prefix + "\n\n" + body + "\n") if prefix else (body + "\n")
        try:
            ast.parse(mod)
        except SyntaxError:
            continue
        out.append((name, mod))
    return out


def combine_split_test_suites(suites: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Split multiple independent generated test modules WITHOUT cross-contaminating their preambles/helpers."""
    combined: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for prefix, src in suites:
        if not src or not src.strip():
            continue
        for name, mod_src in split_pytest_functions(src):
            full_name = f"{prefix}__{name}" if prefix else name
            while full_name in seen_names:
                full_name = f"{full_name}_dup"
            seen_names.add(full_name)
            combined.append((full_name, mod_src))
    return combined


def run_single_generated_test(
    source_files: Mapping[str, str],
    test_source: str,
    *,
    timeout_s: float = 4.0,
) -> bool:
    """Execute one generated pytest test file in a clean isolated worker."""
    return run_single_generated_test_detailed(source_files, "test_generated", test_source, timeout_s=timeout_s).passed


@dataclass(frozen=True)
class CrossVerifyDecision:
    chosen: str  # "A" or "B"
    reason: str
    total_generated: int
    valid_tests: int
    pass_a: int
    pass_b: int
    agree_both_pass: int


@dataclass(frozen=True)
class CandidatePatch:
    name: str
    edits: Mapping[str, str]
    public_ok: bool


@dataclass(frozen=True)
class MultiCrossVerifyDecision:
    chosen_name: str
    chosen_index: int
    reason: str
    total_generated: int
    valid_tests: int
    scores_by_name: dict[str, int]


def select_best_candidate_codet(
    task: RealisticTask,
    candidates: Sequence[CandidatePatch],
    generated_test_source: str,
    *,
    test_runner: Callable[[Mapping[str, str], str], bool] = run_single_generated_test,
) -> MultiCrossVerifyDecision:
    """General N-candidate CodeT-Lite cross-verification selector with strict anchor anti-regression.

    Candidate 0 is treated as the zero-regression anchor (Base `T=2, s=0.0`):
      - Only `public_ok` candidates are eligible.
      - Generated spec tests that fail ALL eligible candidates are discarded (CodeT validity filter).
      - Another candidate beats the anchor ONLY if its valid spec-test pass count is STRICTLY greater
        (ties always preserve the lowest-index candidate, guaranteeing anchor preservation on ties).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    reject_duplicate_candidate_names(candidates)
    eligible = [(i, c) for i, c in enumerate(candidates) if c.public_ok and c.edits]
    if not eligible:
        return MultiCrossVerifyDecision(candidates[0].name, 0, "no_public_ok_candidate", 0, 0, {})
    if len(eligible) == 1:
        i0, c0 = eligible[0]
        return MultiCrossVerifyDecision(c0.name, i0, f"only_{c0.name}_public_ok", 0, 0, {c0.name: 0})

    # Deduplicate identical patches while preserving earliest index (anchor priority)
    unique_groups: list[tuple[int, CandidatePatch]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()
    for i, c in eligible:
        sig = tuple(sorted((k, v) for k, v in c.edits.items()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_groups.append((i, c))
    if len(unique_groups) == 1:
        i0, c0 = unique_groups[0]
        return MultiCrossVerifyDecision(c0.name, i0, "all_eligible_identical", 0, 0, {c0.name: 0})

    tests = split_pytest_functions(generated_test_source)
    if not tests:
        i0, c0 = unique_groups[0]
        return MultiCrossVerifyDecision(c0.name, i0, "no_valid_generated_tests", 0, 0, {c.name: 0 for _, c in unique_groups})

    src_base = _source(task.files)
    file_maps = [(i, c, {**src_base, **c.edits}) for i, c in unique_groups]
    scores: dict[str, int] = {c.name: 0 for _, c in unique_groups}
    valid = 0
    for _, tsrc in tests:
        outcomes = [bool(test_runner(fm, tsrc)) for _, _, fm in file_maps]
        if not any(outcomes):
            continue  # CodeT validity filter: ignore broken generated test failing every candidate
        valid += 1
        for (_, c, _), ok in zip(file_maps, outcomes):
            if ok:
                scores[c.name] += 1

    # Pick highest score; Python's max() preserves earliest item on ties (anchor anti-regression!)
    best_i, best_c = max(unique_groups, key=lambda ic: scores[ic[1].name])
    anchor_name = unique_groups[0][1].name
    reason = f"{best_c.name}_strictly_higher_spec_tests" if best_c.name != anchor_name else f"{anchor_name}_retained_anchor"
    return MultiCrossVerifyDecision(best_c.name, best_i, reason, len(tests), valid, scores)


def select_by_cross_verification(
    task: RealisticTask,
    edits_a: Mapping[str, str] | None,
    public_ok_a: bool,
    edits_b: Mapping[str, str] | None,
    public_ok_b: bool,
    generated_test_source: str,
    *,
    test_runner: Callable[[Mapping[str, str], str], bool] = run_single_generated_test,
) -> CrossVerifyDecision:
    """Pure, deterministic CodeT-Lite cross-verification selector with strict anti-regression invariant."""
    if public_ok_a and not public_ok_b:
        return CrossVerifyDecision("A", "only_A_public_ok", 0, 0, 0, 0, 0)
    if public_ok_b and not public_ok_a:
        return CrossVerifyDecision("B", "only_B_public_ok", 0, 0, 0, 0, 0)
    if not public_ok_a and not public_ok_b:
        return CrossVerifyDecision("A", "both_public_failed", 0, 0, 0, 0, 0)
    if edits_a == edits_b:
        return CrossVerifyDecision("A", "identical_patches", 0, 0, 0, 0, 0)

    src_base = _source(task.files)
    files_a = {**src_base, **(edits_a or {})}
    files_b = {**src_base, **(edits_b or {})}
    tests = split_pytest_functions(generated_test_source)
    if not tests:
        return CrossVerifyDecision("A", "no_valid_generated_tests", 0, 0, 0, 0, 0)

    valid = pass_a = pass_b = agree = 0
    for _, tsrc in tests:
        ok_a = bool(test_runner(files_a, tsrc))
        ok_b = bool(test_runner(files_b, tsrc))
        if not ok_a and not ok_b:
            continue  # CodeT validity filter: discard invalid/hallucinated test that fails both candidates
        valid += 1
        if ok_a:
            pass_a += 1
        if ok_b:
            pass_b += 1
        if ok_a and ok_b:
            agree += 1

    if pass_b > pass_a:
        return CrossVerifyDecision("B", "B_strictly_higher_spec_tests", len(tests), valid, pass_a, pass_b, agree)
    return CrossVerifyDecision("A", "A_retained_anchor", len(tests), valid, pass_a, pass_b, agree)


def _build_task_spec_user_msg(task: RealisticTask) -> str:
    spec = task.files.get("docs/spec.md", "")
    pub = task.files.get(PUBLIC, "")
    skels = "\n\n".join(
        f"### {path}\n```python\n{content}\n```"
        for path, content in sorted(task.files.items())
        if path.startswith("src/") and path.endswith(".py")
    )
    return (
        f"## Task Prompt\n{task.prompt}\n\n"
        f"## docs/spec.md\n{spec}\n\n"
        f"## Initial Source Skeletons (pre-edit)\n{skels}\n\n"
        f"## Existing {PUBLIC}\n```python\n{pub}\n```\n"
    )


def _post_chat_completion(
    *,
    base_url: str,
    api_key: str,
    body: Mapping[str, Any],
    timeout_s: float = 180.0,
    caps: BackendCapabilities | None = None,
    headers: Mapping[str, str] | None = None,
    usage_sink: dict[str, int] | None = None,
) -> str:
    """POST a chat completion after stripping fields/headers the backend does not support.

    `caps` defaults to inference from `body["model"]`; unknown model ids keep the legacy Qwen 3.8
    Looped payload unchanged, while e.g. `Qwen4-35B-A3B` never receives `loop_passes`/`super_scale`.
    When `usage_sink` is given, the OpenAI `usage` block (`prompt_tokens`, `completion_tokens`,
    `total_tokens`) is accumulated into it and `llm_calls` is incremented.
    """
    caps = caps or infer_backend_capabilities(str(body.get("model") or ""))
    body, extra_hdr = sanitize_chat_payload(body, caps, headers=headers)
    hdr = {"Content-Type": "application/json", **extra_hdr}
    if api_key:
        hdr["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=hdr,
        method="POST",
    )
    with safe_urlopen(req, timeout=timeout_s) as resp:
        raw_resp = resp.read()
    try:
        data = json.loads(raw_resp.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise urllib.error.URLError(f"invalid JSON from upstream: {exc}") from exc
    if usage_sink is not None:
        accumulate_chat_usage(usage_sink, data.get("usage") if isinstance(data, Mapping) else None)
    return _chat_completion_text(data, usage_sink=usage_sink)


def _chat_completion_text(data: Any, *, usage_sink: dict[str, int] | None = None) -> str:
    """Return the answer text of an OpenAI-style chat completion, never silently hiding truncation.

    * `message.content` is the answer. When it is empty but the backend split reasoning into
      `message.reasoning_content` (llama.cpp / vLLM reasoning parsers), the reasoning is returned wrapped as
      an UNCLOSED `<think>` block, so every extractor's think-stripping yields "" (no reasoning prose is
      ever parsed as code) while the caller still sees a well-formed string.
    * `finish_reason == "length"` (the token budget ran out, typically inside `<think>`) is logged to
      stderr and counted in `usage_sink["truncated_calls"]` instead of being swallowed.
    """
    choices = data.get("choices") if isinstance(data, Mapping) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return ""
    choice = choices[0]
    message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
    content = message.get("content")
    content = content if isinstance(content, str) else ("" if content is None else str(content))
    reasoning = message.get("reasoning_content")
    reasoning = reasoning if isinstance(reasoning, str) else ""
    finish = choice.get("finish_reason")
    if finish == "length":
        if usage_sink is not None:
            usage_sink["truncated_calls"] = usage_sink.get("truncated_calls", 0) + 1
        where = "inside reasoning (no answer content)" if (not content.strip() and reasoning) else "in the answer"
        print(f"[fn_adapter] chat completion truncated (finish_reason=length) {where}; "
              f"content_chars={len(content)} reasoning_chars={len(reasoning)}", file=sys.stderr)
    if content.strip():
        return content
    if reasoning:
        return f"<think>{reasoning}"
    return content


def accumulate_chat_usage(sink: dict[str, int], usage: Any) -> None:
    """Add one OpenAI-style `usage` block to `sink` (missing / malformed counts are treated as 0)."""

    def _n(key: str) -> int:
        v = usage.get(key) if isinstance(usage, Mapping) else None
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0

    prompt, completion = _n("prompt_tokens"), _n("completion_tokens")
    total = _n("total_tokens") or (prompt + completion)
    sink["prompt_tokens"] = sink.get("prompt_tokens", 0) + prompt
    sink["completion_tokens"] = sink.get("completion_tokens", 0) + completion
    sink["total_tokens"] = sink.get("total_tokens", 0) + total
    sink["llm_calls"] = sink.get("llm_calls", 0) + 1


def _generate_tests_http(
    system_prompt: str,
    user_msg: str,
    *,
    base_url: str,
    model: str,
    api_key: str,
    seed: int,
    temperature: float,
    loop_passes: int,
    max_tokens: int,
    caps: BackendCapabilities | None = None,
) -> str:
    caps = caps or infer_backend_capabilities(model)
    body = {
        "model": model,
        "temperature": float(temperature),
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
        "loop_passes": int(loop_passes),
        "super_scale": 0.0,
        "experimental_speed_projection": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    body, _ = sanitize_chat_payload(body, caps)
    return extract_python_code_block(_post_chat_completion(base_url=base_url, api_key=api_key, body=body, caps=caps))


def generate_spec_tests_via_http(
    task: RealisticTask,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 42,
    temperature: float = 0.0,
    loop_passes: int = 2,
    caps: BackendCapabilities | None = None,
) -> str:
    """Synthesize independent edge-case pytest tests strictly from docs/spec.md + initial skeleton + test_public.py."""
    return _generate_tests_http(
        SPEC_TEST_GEN_PROMPT, _build_task_spec_user_msg(task),
        base_url=base_url, model=model, api_key=api_key, seed=seed,
        temperature=temperature, loop_passes=loop_passes, max_tokens=3072, caps=caps,
    )


@dataclass(frozen=True)
class TestOutcome:
    __test__ = False
    name: str
    passed: bool
    traceback_excerpt: str
    test_source: str


def safe_relative_targets(source_files: Mapping[str, str]) -> list[tuple[tuple[str, ...], str]]:
    """Validate every `source_files` path with `repo_apex.validate_rel_path` (raises `ValueError`).

    Returns `[(path_parts, content)]`; nothing is written, so a single bad path rejects the whole map
    before any directory or file is created.
    """
    from .repo_apex import validate_rel_path  # lazy: repo_apex imports this module

    if not isinstance(source_files, Mapping):
        raise ValueError("source files must be a mapping of relative path -> text")
    plan: list[tuple[tuple[str, ...], str]] = []
    seen_files: set[tuple[str, ...]] = set()
    seen_dirs: set[tuple[str, ...]] = set()
    for rel, content in source_files.items():
        if not isinstance(rel, str) or not isinstance(content, str):
            raise ValueError("source file paths and contents must be strings")
        parts = tuple(validate_rel_path(rel).parts)
        norm = tuple(p.lower() for p in parts) if os.name == "nt" else parts
        if norm in seen_dirs:
            raise ValueError(f"conflicting file and directory path: {'/'.join(parts)!r}")
        for k in range(1, len(norm)):
            prefix = norm[:k]
            if prefix in seen_files:
                raise ValueError(f"conflicting file and directory path: {'/'.join(parts[:k])!r}")
            seen_dirs.add(prefix)
        seen_files.add(norm)
        plan.append((parts, content))
    return plan


def reject_duplicate_candidate_names(candidates: Sequence[Any]) -> None:
    """Raise `ValueError` when two candidates share a name (scores / results are keyed by name)."""
    names = [getattr(c, "name", None) for c in candidates]
    dupes = sorted({str(n) for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate candidate names: {dupes}")


def run_single_generated_test_detailed(
    source_files: Mapping[str, str],
    test_name: str,
    test_source: str,
    *,
    timeout_s: float = 4.0,
) -> TestOutcome:
    """Execute one isolated pytest test function in a persistent worker and capture concise traceback on failure."""
    # Validate EVERY path before creating anything (no traversal / absolute / `.git` / Windows ADS).
    plan = safe_relative_targets(source_files)
    with tempfile.TemporaryDirectory(prefix="xverify_") as td:
        root = Path(td).resolve()
        for parts, content in plan:
            p = (root / Path(*parts)).resolve()
            if not p.is_relative_to(root):
                raise ValueError(f"path escape detected: {'/'.join(parts)!r}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        tfile = root / "tests" / "test_generated_spec.py"
        tfile.parent.mkdir(parents=True, exist_ok=True)
        tfile.write_text(test_source, encoding="utf-8")
        res = run_in_worker(
            {
                "kind": "pytest_unit",
                "cwd": str(root),
                "extra_path": [str(root / "src"), str(root)],
                "test_file": str(tfile),
                "test_source": test_source,
            },
            timeout_s=timeout_s,
        )
        status = res.get("status")
        if status == "timeout":
            return TestOutcome(test_name, False, f"TimeoutExpired ({timeout_s}s)", test_source)
        if status == "crashed":
            return TestOutcome(test_name, False, f"OSError: worker crashed (rc={res.get('rc', -1)})", test_source)
        ok = status == "done" and res.get("rc") == 0
        tb = "" if ok else str(res.get("output") or res.get("error") or "")[-1400:]
        return TestOutcome(test_name, ok, tb, test_source)


def evaluate_tests_parallel(
    source_files: Mapping[str, str],
    tests: Sequence[tuple[str, str]],
    *,
    max_workers: int = 4,
    timeout_s: float = 4.0,
    runner: Callable[[Mapping[str, str], str, str], TestOutcome] | None = None,
) -> list[TestOutcome]:
    """Run isolated generated test functions in parallel while preserving input order."""
    if not tests:
        return []
    fn = runner or (lambda fm, nm, src: run_single_generated_test_detailed(fm, nm, src, timeout_s=timeout_s))
    if max_workers <= 1 or len(tests) <= 1 or runner is not None:
        return [fn(source_files, name, src) for name, src in tests]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tests))) as ex:
        futs = [ex.submit(fn, source_files, name, src) for name, src in tests]
        return [f.result() for f in futs]


def generate_metamorphic_tests_via_http(
    task: RealisticTask,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 101,
    temperature: float = 0.35,
    loop_passes: int = 2,
    caps: BackendCapabilities | None = None,
) -> str:
    """Synthesize metamorphic, postcondition, and small-N brute-force oracle pytest tests from docs/spec.md ONLY."""
    return _generate_tests_http(
        METAMORPHIC_PROPERTY_TEST_PROMPT, _build_task_spec_user_msg(task),
        base_url=base_url, model=model, api_key=api_key, seed=seed,
        temperature=temperature, loop_passes=loop_passes, max_tokens=3584, caps=caps,
    )


def build_candidate_unified_diff(
    src_base: Mapping[str, str],
    edits_1: Mapping[str, str],
    edits_2: Mapping[str, str],
    *,
    max_chars: int = 6000,
) -> str:
    """Build a compact anonymous unified diff between two competing candidate file maps."""
    files_1 = {**src_base, **edits_1}
    files_2 = {**src_base, **edits_2}
    chunks: list[str] = []
    for path in sorted(set(files_1) | set(files_2)):
        a = files_1.get(path, "").splitlines(keepends=True)
        b = files_2.get(path, "").splitlines(keepends=True)
        if a == b:
            continue
        diff = "".join(
            difflib.unified_diff(a, b, fromfile=f"Implementation_1/{path}", tofile=f"Implementation_2/{path}", n=3)
        )
        if diff:
            chunks.append(diff)
    text = "\n".join(chunks).strip()
    return text[:max_chars]


def generate_differential_tests_via_http(
    task: RealisticTask,
    edits_1: Mapping[str, str],
    edits_2: Mapping[str, str],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 77,
    temperature: float = 0.0,
    loop_passes: int = 2,
    caps: BackendCapabilities | None = None,
) -> str:
    """Synthesize targeted distinguishing pytest tests strictly from docs/spec.md + diff(Impl 1, Impl 2)."""
    spec = task.files.get("docs/spec.md", "")
    pub = task.files.get(PUBLIC, "")
    diff_txt = build_candidate_unified_diff(_source(task.files), edits_1, edits_2)
    if not diff_txt:
        return ""
    user_msg = (
        f"## Task Prompt\n{task.prompt}\n\n"
        f"## docs/spec.md (sole ground truth)\n{spec}\n\n"
        f"## Existing {PUBLIC}\n```python\n{pub}\n```\n\n"
        f"## Unified Diff Between Anonymous Candidates\n```diff\n{diff_txt}\n```\n"
    )
    return _generate_tests_http(
        DIFFERENTIAL_TEST_GEN_PROMPT, user_msg,
        base_url=base_url, model=model, api_key=api_key, seed=seed,
        temperature=temperature, loop_passes=loop_passes, max_tokens=3072, caps=caps,
    )


def evaluate_pareto_cegis_acceptance(
    base_pass_set: set[str] | frozenset[str],
    repaired_pass_set: set[str] | frozenset[str],
    *,
    repaired_public_ok: bool,
    anti_hardcoding: AntiHardcodingVerdict | None = None,
) -> tuple[bool, str]:
    """Strict Pareto Superset Anti-Regression Gate for CEGIS counterexample repair.

    Accepts a repaired patch ONLY if:
      1. It passes 100% of the fixed public suite (`repaired_public_ok == True`), AND
      2. It passes EVERY spec/property test previously passed by the base patch (`repaired >= base`), AND
      3. It passes STRICTLY MORE spec/property tests than the base patch (`len(repaired) > len(base)`), AND
      4. (when `anti_hardcoding` is given) it is not flagged as test-literal reward hacking.
    """
    if not repaired_public_ok:
        return False, "rejected_public_failed"
    lost = set(base_pass_set) - set(repaired_pass_set)
    if lost:
        return False, f"rejected_regressed_{len(lost)}_passing_tests"
    gained = set(repaired_pass_set) - set(base_pass_set)
    if not gained:
        return False, "rejected_no_strict_gain"
    if anti_hardcoding is not None and anti_hardcoding.flagged:
        return False, ANTI_HARDCODING_REJECT_REASON
    return True, f"accepted_pareto_gain_+{len(gained)}"


def evaluate_pareto_cegis_acceptance_guarded(
    base_pass_set: set[str] | frozenset[str],
    repaired_pass_set: set[str] | frozenset[str],
    *,
    repaired_public_ok: bool,
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    failing_tests: Sequence[Any],
    language: str = "python",
) -> tuple[bool, str, AntiHardcodingVerdict]:
    """Strict Pareto gate + AST anti-hardcoding gate. Returns `(accepted, reason, verdict)`.

    `before_files` are the pre-repair file contents, `after_files` the repaired ones, and
    `failing_tests` the counterexamples shown to the repairer (TestOutcome / mappings / strings).
    """
    verdict = check_cegis_hardcoding_overfit(before_files, after_files, failing_tests, language=language)
    accepted, reason = evaluate_pareto_cegis_acceptance(
        base_pass_set, repaired_pass_set, repaired_public_ok=repaired_public_ok, anti_hardcoding=verdict
    )
    return accepted, reason, verdict


def scan_json_objects(text: str) -> list[dict[str, Any]]:
    """Every top-level JSON object decodable at some `{` in `text` (via `json.JSONDecoder.raw_decode`).

    Unlike a greedy `\\{.*\\}` regex, prose braces before/after the payload (`{x}`, `set {1, 2}`) never
    swallow the real object; objects carrying a `"files"` key are returned first.
    """
    dec = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = text.find("{", end)
    return sorted(found, key=lambda o: 0 if isinstance(o.get("files"), dict) else 1)


def parse_cegis_repair_response(text: str, allowed_paths: set[str] | frozenset[str]) -> dict[str, str] | None:
    """Parse CEGIS repair output (`NO_BUG`, JSON `{"files": {...}}`, or single-file ```python``` block)."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        text = text.split("<think>", 1)[0]
    stripped = text.strip()
    if not stripped or re.fullmatch(r"`*NO_BUG`*", stripped, flags=re.IGNORECASE):
        return None
    candidates: list[Any] = []
    for blk in re.findall(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE):
        try:
            candidates.append(json.loads(blk.strip()))
        except ValueError:
            candidates.extend(scan_json_objects(blk))
    candidates.extend(scan_json_objects(stripped))
    for obj in candidates:
        if not isinstance(obj, dict):
            continue
        files_obj = obj.get("files") if isinstance(obj.get("files"), dict) else obj
        if not isinstance(files_obj, dict) or not files_obj:
            continue
        out: dict[str, str] = {}
        valid = True
        for path, content in files_obj.items():
            if path not in allowed_paths or not isinstance(content, str) or not content.strip():
                valid = False
                break
            if path.endswith(".py"):
                try:
                    ast.parse(content, filename=path)
                except SyntaxError:
                    valid = False
                    break
            out[path] = content if content.endswith("\n") else content + "\n"
        if valid and out:
            return out

    # Fallback: if model returned a single fenced ```python``` block for a single-file edit target
    if len(allowed_paths) == 1:
        py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
        if py_blocks:
            code = max(py_blocks, key=len).strip() + "\n"
            only_path = next(iter(allowed_paths))
            if not only_path.endswith(".py"):
                return {only_path: code}
            try:
                ast.parse(code, filename=only_path)
                return {only_path: code}
            except SyntaxError:
                pass
    return None


def cegis_repair_patch_via_http(
    task: RealisticTask,
    current_edits: Mapping[str, str],
    failing_outcomes: Sequence[TestOutcome],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 42,
    temperature: float = 0.0,
    loop_passes: int = 2,
    super_scale: float = 0.0,
    max_failures_shown: int = 4,
    caps: BackendCapabilities | None = None,
    cegis_max_tokens: int = DEFAULT_CEGIS_MAX_TOKENS,
) -> dict[str, str] | None:
    """Attempt a 1-shot surgical CEGIS repair strictly from docs/spec.md + failing independent spec tests.

    `cegis_max_tokens` (default 12288) leaves room for thinking-enabled backends (e.g. `Qwen4-35B-A3B`) to
    finish `<think>` AND emit the complete repaired file(s)."""
    if not failing_outcomes:
        return None
    src_base = _source(task.files)
    cur_files = {**src_base, **current_edits}
    spec = task.files.get("docs/spec.md", "")
    src_block = "\n\n".join(
        f"### {p}\n```python\n{c}\n```" for p, c in sorted(cur_files.items())
    )
    fail_blocks = []
    for o in list(failing_outcomes)[:max_failures_shown]:
        fail_blocks.append(
            f"#### Failing Test: `{o.name}`\n```python\n{o.test_source.strip()}\n```\n"
            f"Traceback:\n```\n{o.traceback_excerpt.strip()}\n```"
        )
    user_msg = (
        f"## Task Prompt\n{task.prompt}\n\n"
        f"## docs/spec.md (sole ground truth)\n{spec}\n\n"
        f"## Current Implementation in src/\n{src_block}\n\n"
        f"## Failing Independent Spec/Property Tests\n" + "\n\n".join(fail_blocks) + "\n"
    )
    body = {
        "model": model,
        "temperature": float(temperature),
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": int(cegis_max_tokens),
        "stream": False,
        "loop_passes": int(loop_passes),
        "super_scale": float(super_scale),
        "experimental_speed_projection": False,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [
            {"role": "system", "content": CEGIS_REPAIR_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    caps = caps or infer_backend_capabilities(model)
    body, _ = sanitize_chat_payload(body, caps)
    raw = _post_chat_completion(base_url=base_url, api_key=api_key, body=body, timeout_s=240.0, caps=caps)
    allowed_targets = set(current_edits.keys()) if len(current_edits) == 1 else set(src_base.keys())
    repaired = parse_cegis_repair_response(raw, set(src_base.keys())) or parse_cegis_repair_response(raw, allowed_targets)
    if not repaired:
        return None
    merged = {**current_edits, **repaired}
    # Keep only files that actually differ from original skeleton
    return {k: v for k, v in merged.items() if src_base.get(k) != v}


@dataclass(frozen=True)
class PartialCheckpoint:
    name: str
    edits: dict[str, str]
    syntax_ok: bool
    public_passed: int
    changed_lines: int
    last_test_output: str


def extract_partial_workspace_from_trajectory(
    task: RealisticTask,
    name: str,
    messages: Sequence[Mapping[str, Any]],
) -> PartialCheckpoint:
    """Deterministically reconstruct the exact partial workspace and last public pytest output from a trajectory.

    Never touches hidden tests; replays only successful `edit_file` calls from `trajectory_out["messages"]`.
    """
    orig_src = _source(task.files)
    files = dict(orig_src)
    pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}
    last_test_output = ""

    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                cid = tc.get("id")
                fn = tc.get("function") or {}
                fname = fn.get("name")
                raw_args = fn.get("arguments")
                if not isinstance(cid, str) or not isinstance(fname, str) or not isinstance(raw_args, str):
                    continue
                try:
                    parsed = json.loads(raw_args)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    pending_calls[cid] = (fname, parsed)
        elif role == "tool":
            cid = msg.get("tool_call_id")
            if not isinstance(cid, str) or cid not in pending_calls:
                continue
            fname, args = pending_calls.pop(cid)
            content = str(msg.get("content") or "")
            try:
                res_obj = json.loads(content)
            except ValueError:
                res_obj = {}
            inner = res_obj.get("result") if isinstance(res_obj, dict) and isinstance(res_obj.get("result"), dict) else res_obj
            if fname == "edit_file":
                path = args.get("path")
                old = args.get("old_text")
                new = args.get("new_text")
                if (
                    isinstance(path, str)
                    and path in files
                    and isinstance(old, str)
                    and isinstance(new, str)
                    and isinstance(inner, dict)
                    and inner.get("edited") == path
                    and files[path].count(old) == 1
                ):
                    files[path] = files[path].replace(old, new, 1)
            elif fname == "run_tests" and isinstance(inner, dict):
                out = str(inner.get("output") or "")
                if out:
                    last_test_output = out[-2000:]

    edits = {k: v for k, v in files.items() if orig_src.get(k) != v}
    syntax_ok = bool(edits)
    for path, content in edits.items():
        try:
            ast.parse(content, filename=path)
        except SyntaxError:
            syntax_ok = False
            break

    changed_lines = 0
    for path, content in edits.items():
        diff_lines = list(difflib.unified_diff(orig_src[path].splitlines(), content.splitlines(), n=0))
        changed_lines += sum(1 for ln in diff_lines if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")))

    public_passed = 0
    if edits and syntax_ok:
        try:
            pr = _run_real_pytest({**orig_src, **edits}, {PUBLIC: task.files[PUBLIC]}, timeout_s=15.0)
            public_passed = pr.passed_count if pr.collected == task.public_test_count else 0
            if pr.output:
                last_test_output = pr.output[-2000:]
        except Exception:
            public_passed = 0

    return PartialCheckpoint(
        name=name,
        edits=edits,
        syntax_ok=syntax_ok,
        public_passed=public_passed,
        changed_lines=changed_lines,
        last_test_output=last_test_output,
    )


def select_best_partial_checkpoint(checkpoints: Sequence[PartialCheckpoint]) -> PartialCheckpoint | None:
    """Rank partial workspaces strictly on public evidence: non-empty edits, syntax_ok, public_passed, substance."""
    nonempty = [c for c in checkpoints if c.edits]
    if not nonempty:
        return None
    return max(
        nonempty,
        key=lambda c: (int(c.syntax_ok), int(c.public_passed), int(c.changed_lines)),
    )


def build_warm_handoff_task(task: RealisticTask, checkpoint: PartialCheckpoint) -> RealisticTask:
    """Clone `task` pre-populated with a partial checkpoint and its exact public pytest diagnostics.

    Strictly preserves all budget limits and never reveals hidden tests.
    """
    warm_files = {**task.files, **checkpoint.edits}
    edited_list = ", ".join(sorted(checkpoint.edits.keys()))
    diag = checkpoint.last_test_output.strip() or "(no pytest run recorded yet — run run_tests first)"
    handoff_note = (
        "\n\n[WARM-HANDOFF CHECKPOINT]\n"
        f"A previous attempt already edited: {edited_list} (syntax_ok={checkpoint.syntax_ok}, "
        f"public_passed={checkpoint.public_passed}/{task.public_test_count}) and hit the turn limit.\n"
        "The current workspace ALREADY contains that partial implementation — do NOT rewrite from scratch "
        "unless fundamentally broken. Inspect the edited source against `docs/spec.md`, fix the remaining "
        "issue(s) shown in the public test output below, verify with `run_tests`, and call `finish`.\n\n"
        f"Last public `run_tests` output:\n```\n{diag[-1600:]}\n```\n"
    )
    return replace(task, files=warm_files, prompt=task.prompt + handoff_note)


def select_best_candidate_apex(
    task: RealisticTask,
    candidates: Sequence[CandidatePatch],
    generated_test_source: str,
    *,
    differential_test_generator: Callable[[Mapping[str, str], Mapping[str, str]], str] | None = None,
    test_runner: Callable[[Mapping[str, str], str], bool] = run_single_generated_test,
) -> tuple[MultiCrossVerifyDecision, dict[str, Any]]:
    """APEX N-candidate selector: CodeT validity filter + Behavioral Differential Tie-Breaker + Anchor preservation."""
    base_dec = select_best_candidate_codet(task, candidates, generated_test_source, test_runner=test_runner)
    meta: dict[str, Any] = {"differential_triggered": False, "differential_valid": 0, "differential_scores": {}}
    if not base_dec.scores_by_name or len(base_dec.scores_by_name) < 2 or differential_test_generator is None:
        return base_dec, meta

    top_score = max(base_dec.scores_by_name.values())
    tied_names = [nm for nm, sc in base_dec.scores_by_name.items() if sc == top_score]
    if len(tied_names) < 2:
        return base_dec, meta

    by_name = {c.name: (i, c) for i, c in enumerate(candidates)}
    # De-duplicate identical tied patches (keep earliest), preserving candidate order.
    tied: list[tuple[int, CandidatePatch]] = []
    seen_edits: list[Mapping[str, str]] = []
    for nm in tied_names:
        i_t, c_t = by_name[nm]
        if any(c_t.edits == e for e in seen_edits):
            continue
        seen_edits.append(c_t.edits)
        tied.append((i_t, c_t))
    if len(tied) < 2:
        return base_dec, meta

    # Differential tests from at most 2 pairs (tied[0] vs tied[1], and tied[0] vs tied[2] for a 3+-way
    # tie) bound LLM cost; the merged, de-duplicated suite is then run on EVERY tied candidate.
    pairs = [(tied[0], tied[1])] + ([(tied[0], tied[2])] if len(tied) >= 3 else [])
    meta["differential_triggered"] = True
    meta["differential_pairs"] = [[a[1].name, b[1].name] for a, b in pairs]
    diff_tests: list[tuple[str, str]] = []
    seen_src: set[str] = set()
    for (_, ca), (_, cb) in pairs:
        for nm, tsrc in split_pytest_functions(differential_test_generator(ca.edits, cb.edits)):
            if tsrc.strip() in seen_src:
                continue
            seen_src.add(tsrc.strip())
            diff_tests.append((nm, tsrc))
    if not diff_tests:
        return base_dec, meta

    src_base = _source(task.files)
    fmaps = {c.name: {**src_base, **c.edits} for _, c in tied}
    d_valid = 0
    d_scores = {c.name: 0 for _, c in tied}
    for _, tsrc in diff_tests:
        oks = {c.name: bool(test_runner(fmaps[c.name], tsrc)) for _, c in tied}
        if not any(oks.values()):
            continue
        d_valid += 1
        for nm, ok in oks.items():
            d_scores[nm] += int(ok)

    meta["differential_valid"] = d_valid
    meta["differential_scores"] = dict(d_scores)
    combined = dict(base_dec.scores_by_name)
    for nm, sc in d_scores.items():
        combined[nm] = combined.get(nm, 0) + sc

    best = max(d_scores.values())
    winners = [(i, c) for i, c in tied if d_scores[c.name] == best]
    total_generated = base_dec.total_generated + len(diff_tests)
    valid_tests = base_dec.valid_tests + d_valid
    if len(winners) == 1:
        i_w, c_w = winners[0]
        return (
            MultiCrossVerifyDecision(
                chosen_name=c_w.name,
                chosen_index=i_w,
                reason=f"{c_w.name}_won_differential_tiebreak",
                total_generated=total_generated,
                valid_tests=valid_tests,
                scores_by_name=combined,
            ),
            meta,
        )
    # Still tied: keep the CodeT anchor if it is among the best, else the earliest best candidate.
    if any(c.name == base_dec.chosen_name for _, c in winners):
        i_w, name_w = base_dec.chosen_index, base_dec.chosen_name
    else:
        i_w, name_w = winners[0][0], winners[0][1].name
    return (
        MultiCrossVerifyDecision(
            chosen_name=name_w,
            chosen_index=i_w,
            reason=f"{base_dec.reason}_after_diff_tie",
            total_generated=total_generated,
            valid_tests=valid_tests,
            scores_by_name=combined,
        ),
        meta,
    )
