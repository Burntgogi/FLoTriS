"""Multi-language `LanguageAdapter` layer for repository-level APEX verification (`repo_apex.py`).

Each adapter knows, for one language/toolchain, how to:

  * `detect(repo_dir, test_cmd, touched_paths)`: decide whether a repository / PR belongs to it;
  * `available()`: check that the toolchain exists on this host (never fake-pass when it does not);
  * `collect_test_files(repo_dir)`: pick existing test files + manifest for zero-leakage context;
  * `extract_test_code(llm_output)` and `split_tests(test_source)`: turn an LLM test file into
    individually executable `(test_name, standalone_test_file)` units (lexically aware parsers);
  * `run_single_test(repo_dir, edits, test_name, test_source)`: execute ONE unit against
    `repo + edits` inside a disposable temp checkout and return a `TestOutcome`;
  * `is_clean_spec_assertion_failure(outcome)`: separate clean spec assertion failures (eligible for
    Unanimous-Failure CEGIS rescue) from broken tests (syntax / reference / type / import / timeout);
  * `prompts(repo_dir)`: Spec, Metamorphic/Property, Differential and CEGIS prompts for the language.

Adapters:
  * `PythonPytestAdapter`      (`python`)     - wraps the existing pytest pipeline in `repo_apex`.
  * `JavaScriptNodeTestAdapter` (`javascript`) - Node >= 18 built-in `node --test`, zero dependencies,
    ESM (`.mjs`) / CommonJS (`.cjs`) aware.
  * `GoTestAdapter`            (`go`)         - `go test -run '^TestX$'`.
  * `RustCargoAdapter`         (`rust`)       - `cargo test --test <file> -- --exact <name>`.

`select_language_adapter(repo_dir, test_cmd, touched_paths)` returns the matching adapter or None.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from .cross_verify_plugin import (
    CEGIS_REPAIR_SYSTEM_PROMPT,
    DIFFERENTIAL_TEST_GEN_PROMPT,
    METAMORPHIC_PROPERTY_TEST_PROMPT,
    SPEC_TEST_GEN_PROMPT,
    TestOutcome,
    extract_python_code_block,
    parse_cegis_repair_response,
    split_pytest_functions,
)

# --------------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LanguagePrompts:
    spec: str
    metamorphic: str
    differential: str
    cegis: str


def _cmd_str(test_cmd: str | Sequence[str]) -> str:
    return test_cmd if isinstance(test_cmd, str) else " ".join(str(x) for x in test_cmd)


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return text.split("<think>", 1)[0]
    return text


def _ra():
    """Lazy import of `repo_apex` (it imports this module; isolation helpers live there)."""
    from . import repo_apex

    return repo_apex


def materialize_isolated_checkout(repo_dir: Path, work: Path, edits: Mapping[str, str]) -> None:
    """Copy `repo_dir` into `work` (excluding `.git`/caches/`node_modules`) and apply validated `edits`."""
    ra = _ra()
    ra._copy_repo_to_temp(repo_dir, work)
    root = work.resolve()
    for rel, content in edits.items():
        p_rel = ra.validate_rel_path(rel)
        dest = (root / Path(*p_rel.parts)).resolve()
        if not dest.is_relative_to(root):
            raise ValueError(f"path escape detected: {rel!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8", newline="\n")


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                env=toolchain_test_env(Path.cwd()),
                capture_output=True,
                timeout=15,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def toolchain_test_env(work: Path, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Allowlisted environment for generated-test runners (`node --test`, `go test`, `cargo test`).

    Built from `repo_apex.build_test_env` (strict allowlist), so secrets present in the parent process
    (`STRATA_API_KEY`, `FLOTRIS_APEX_TOKEN`, `OPENAI_API_KEY`, `AWS_*`, ...) are NEVER inherited by the
    untrusted repository / generated test code.
    """
    return _ra().build_test_env(Path(work), extra_env)


def run_process_tree(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str, bool]:
    """Run `cmd` with a hard deadline, killing the WHOLE process tree on timeout.

    `node --test`, `go test` and `cargo test` spawn child processes; a plain `subprocess.run` timeout
    kills only the parent and can hang on pipes still held by grandchildren. Returns
    `(returncode, combined_output, timed_out)`; a missing binary returns `(127, "OSError: ...", False)`.

    Security: when `env` is None the child gets `toolchain_test_env(cwd)` (allowlist), NEVER the
    parent's full `os.environ`.
    """
    if env is None:
        env = toolchain_test_env(Path(cwd))
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **kwargs,
        )
    except OSError as exc:
        return 127, f"OSError: {exc}", False
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return int(proc.returncode), out or "", False
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out = ""
        return 124, (out or "") + f"\nTimeoutExpired ({timeout_s}s)", True


def _uniq_name(base: str, seen: set[str]) -> str:
    name = base
    k = 2
    while name in seen:
        name = f"{base}_{k}"
        k += 1
    seen.add(name)
    return name


def _sanitize_test_id(raw: str, fallback: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")[:64]
    return s or fallback


def _tail(text: str, n: int = 1600) -> str:
    return (text or "").strip()[-n:]


# --------------------------------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------------------------------


class LanguageAdapter:
    """Protocol/base class. Concrete adapters override every method below."""

    language: str = ""
    display_name: str = ""
    code_fence: str = ""
    source_exts: tuple[str, ...] = ()

    def detect(self, repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
        raise NotImplementedError

    def detect_by_command(self, test_cmd: str | Sequence[str]) -> bool:
        return False

    def available(self) -> bool:
        raise NotImplementedError

    def unavailable_reason(self) -> str:
        return "" if self.available() else f"{self.language} toolchain not found on this host"

    def collect_test_files(self, repo_dir: Path, max_files: int = 2) -> list[str]:
        raise NotImplementedError

    def context_files(self, repo_dir: Path) -> list[str]:
        """Manifest files worth showing the test synthesiser (module format, crate / module name)."""
        return []

    def context_hints(self, repo_dir: Path, touched_paths: Sequence[str] = ()) -> str:
        return ""

    def extract_test_code(self, llm_output: str) -> str:
        raise NotImplementedError

    def split_tests(self, test_source: str) -> list[tuple[str, str]]:
        raise NotImplementedError

    def run_single_test(
        self,
        repo_dir: Path,
        edits: Mapping[str, str],
        test_name: str,
        test_source: str,
        *,
        timeout_s: float = 8.0,
    ) -> TestOutcome:
        raise NotImplementedError

    def is_clean_spec_assertion_failure(self, outcome: TestOutcome) -> bool:
        raise NotImplementedError

    def prompts(self, repo_dir: Path | None = None) -> LanguagePrompts:
        raise NotImplementedError

    def parse_repair_response(self, text: str, allowed_paths: set[str] | frozenset[str]) -> dict[str, str] | None:
        return parse_cegis_repair_response(text, allowed_paths)

    def combine_split_suites(self, suites: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        """Split several generated suites WITHOUT cross-contaminating their preambles; ids are prefixed."""
        combined: list[tuple[str, str]] = []
        seen: set[str] = set()
        for prefix, src in suites:
            if not src or not src.strip():
                continue
            for name, unit in self.split_tests(src):
                full = f"{prefix}__{name}" if prefix else name
                while full in seen:
                    full = f"{full}_dup"
                seen.add(full)
                combined.append((full, unit))
        return combined


# --------------------------------------------------------------------------------------------------
# Python / pytest
# --------------------------------------------------------------------------------------------------


class PythonPytestAdapter(LanguageAdapter):
    language = "python"
    display_name = "Python (pytest)"
    code_fence = "python"
    source_exts = (".py",)

    def detect_by_command(self, test_cmd: str | Sequence[str]) -> bool:
        return "pytest" in _cmd_str(test_cmd).lower()

    def detect(self, repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
        return bool(_ra().is_python_pytest_repo(Path(repo_dir), test_cmd, touched_paths))

    def available(self) -> bool:
        return bool(sys.executable) and importlib.util.find_spec("pytest") is not None

    def unavailable_reason(self) -> str:
        return "" if self.available() else "pytest is not importable by this interpreter"

    def collect_test_files(self, repo_dir: Path, max_files: int = 2) -> list[str]:
        """Identical selection to the original `collect_repo_context` loop (the first `max_files` glob
        hits across the three patterns, duplicates counted), so Python prompts are byte-for-byte stable."""
        root = Path(repo_dir)
        out: list[str] = []
        count = 0
        for pat in ("tests/test_*.py", "test_*.py", "tests/*.py"):
            for p in sorted(root.glob(pat)):
                if count >= max_files:
                    break
                rel = p.relative_to(root).as_posix()
                if rel not in out:
                    out.append(rel)
                count += 1
        return out

    def extract_test_code(self, llm_output: str) -> str:
        return extract_python_code_block(llm_output)

    def split_tests(self, test_source: str) -> list[tuple[str, str]]:
        return split_pytest_functions(test_source)

    def run_single_test(self, repo_dir, edits, test_name, test_source, *, timeout_s: float = 6.0) -> TestOutcome:
        return _ra().run_isolated_repo_pytest(Path(repo_dir), edits, test_name, test_source, timeout_s=timeout_s)

    def is_clean_spec_assertion_failure(self, outcome: TestOutcome) -> bool:
        return _ra().is_clean_spec_assertion_failure(outcome)

    def prompts(self, repo_dir: Path | None = None) -> LanguagePrompts:
        return LanguagePrompts(SPEC_TEST_GEN_PROMPT, METAMORPHIC_PROPERTY_TEST_PROMPT, DIFFERENTIAL_TEST_GEN_PROMPT,
                               CEGIS_REPAIR_SYSTEM_PROMPT)


# --------------------------------------------------------------------------------------------------
# JavaScript / Node `node --test`
# --------------------------------------------------------------------------------------------------

JS_SPEC_TEST_GEN_PROMPT = """You are an independent QA engineer writing edge-case tests for a Node.js repository strictly from the Issue / Specification and the pre-edit base repository context.
You have NOT seen any candidate implementation. Write ONE test file containing 8 to 12 small, fast, independent top-level `test('...', () => { ... })` cases that thoroughly check:
  - Boundary conditions (empty inputs, single element, zero / negative values, exact thresholds)
  - Ordering, tie-breaking, rounding and determinism rules stated in the specification
  - State invariants and EVERY documented error contract (e.g. `assert.throws(() => f(-1), RangeError)`)

Rules:
  - Use ONLY Node.js built-ins: `node:test` and `node:assert/strict` (zero third-party dependencies: no jest / mocha / chai / vitest).
  - Match the module format and import path given in `## Node.js Test Harness` (ESM `import` vs CommonJS `require`).
  - Every test MUST be deterministic and fast (< 0.5s): no network, no real sleeps > 50ms, inject clocks when the API allows it.
  - Never invent behavior that the specification does not state.
  - Return ONLY a single ```javascript ... ``` code block containing the complete test file.
"""

JS_METAMORPHIC_PROPERTY_TEST_PROMPT = """You are a formal-methods engineer writing property-based and metamorphic tests for a Node.js repository strictly from the Issue / Specification and the pre-edit base repository context.
You have NOT seen any candidate implementation. Write ONE test file with 6 to 10 fast, deterministic top-level `test('prop ...', () => { ... })` cases that catch subtle edge-case bugs via:
  1. Postcondition oracles checked over 20-40 inputs from a tiny seeded PRNG written inside the file (e.g. mulberry32(1)); never `Math.random()`.
  2. Small-N brute-force reference oracles (a 5-15 line naive reference inside the test) compared for exact agreement.
  3. Metamorphic / round-trip identities (decode(encode(x)) deep-equals x, permutation invariance, idempotence, monotonicity).
  4. Strict error and boundary contracts documented in the specification (`assert.throws(..., RangeError)` etc.).

Rules:
  - Use ONLY `node:test` and `node:assert/strict` (zero third-party dependencies).
  - Match the module format and import path given in `## Node.js Test Harness`.
  - Never invent behavior the specification does not state; keep every test < 0.5s and self-contained.
  - Return ONLY a single ```javascript ... ``` code block containing the complete test file.
"""

JS_DIFFERENTIAL_TEST_GEN_PROMPT = """You are a differential-testing engineer for a Node.js repository.
Two anonymous candidate implementations (`Implementation 1` and `Implementation 2`) both pass the repository's public `node --test` suite but differ on the lines in the unified diff below.

Strictly according to the Issue / Specification (the sole ground truth), write 6 to 10 small, fast, independent top-level `test('diff ...', () => { ... })` cases targeting the EXACT inputs, boundaries or tie-breaking rules where the two implementations behave differently.

Rules:
  - Determine expected values ONLY from the specification, never from either implementation.
  - Use ONLY `node:test` and `node:assert/strict`; match the module format and import path in `## Node.js Test Harness`.
  - Return ONLY a single ```javascript ... ``` code block containing the complete test file.
"""

JS_CEGIS_REPAIR_SYSTEM_PROMPT = """You are a surgical Counterexample-Guided Inductive Synthesis (CEGIS) debugger for a Node.js repository.
You are given the Issue / Specification (the sole ground truth), the current modified JavaScript files (which already pass the public `node --test` suite), and independently generated `node:test` tests that FAILED on them, with exact failure output.

Check EACH failing test strictly against the specification:
  - If a failing test contradicts the specification, IGNORE it.
  - If failing tests expose a REAL bug, fix ONLY that bug with a GENERAL algorithmic change, preserving the module format (ESM / CommonJS), exports and all passing behavior.
  - NEVER special-case the literal inputs/outputs of the failing tests (no lookup tables or `if (x === <test input>)` branches keyed on test values): such repairs are detected and rejected.

Output format:
  - If NO real bug exists, output ONLY: `NO_BUG`
  - Otherwise output ONLY one JSON object (optionally inside ```json ... ```) mapping each modified relative path to its COMPLETE corrected content:
    `{"files": {"src/foo.js": "...complete file source..."}}`
"""

_JS_TEST_EXTS = (".js", ".mjs", ".cjs")
_JS_FENCE_RE = re.compile(
    r"```[ \t]*(javascript|js|mjs|cjs|jsx|node|nodejs|typescript|ts|tsx|mts|cts)?[ \t]*\r?\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)
_JS_KEYWORDS_BEFORE_REGEX = frozenset({
    "return", "typeof", "instanceof", "in", "of", "new", "delete", "void", "throw", "case", "do", "else",
    "yield", "await",
})
_JS_CONTROL_PAREN_KWS = frozenset({"if", "while", "for", "with"})  # `kw (...) /re/` -> regex, not division
_JS_TEST_FNS = frozenset({"test", "it"})
_JS_GROUP_FNS = frozenset({"describe", "suite"})
_JS_SKIP_MODIFIERS = frozenset({"skip", "todo"})


def _js_mask(src: str) -> str | None:
    """Same-length copy of `src` with comment / string / template / regex CONTENTS blanked to spaces
    (newlines kept), so bracket matching on the mask is lexically exact. Template `${...}` expressions
    stay as code. Returns None for an unterminated string / comment / template / regex."""
    out = list(src)
    n = len(src)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    i = 0
    brace = 0
    tmpl_stack: list[int] = []  # brace depth at each `${`
    paren_ctl: list[bool] = []  # per open `(`: was it the head of `if` / `while` / `for` / `with`?
    prev = ""  # last significant code char (";" after a control head `if (...)`, where a regex may start)
    prev_word = ""
    in_template = False
    while i < n:
        if in_template:
            j = i
            while j < n:
                ch = src[j]
                if ch == "\\":
                    j += 2
                    continue
                if ch == "`" or (ch == "$" and j + 1 < n and src[j + 1] == "{"):
                    break
                j += 1
            if j >= n:
                return None
            if src[j] == "`":
                blank(i, j + 1)
                out[j] = " "
                i = j + 1
                in_template = False
                prev, prev_word = "a", ""  # a completed operand
                continue
            blank(i, j + 2)  # template text + `${`
            tmpl_stack.append(brace)
            i = j + 2
            in_template = False
            prev, prev_word = "(", ""
            continue
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j < 0:
                return None
            blank(i, j + 2)
            i = j + 2
            continue
        if c in "'\"":
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "\n":
                    return None
                j += 1
            if j >= n:
                return None
            blank(i + 1, j)
            i = j + 1
            prev, prev_word = "a", ""
            continue
        if c == "`":
            out[i] = " "
            i += 1
            in_template = True
            continue
        if c == "}" and tmpl_stack and tmpl_stack[-1] == brace:
            tmpl_stack.pop()
            out[i] = " "
            i += 1
            in_template = True
            continue
        if c == "/":
            is_regex = (not prev) or (prev in "(,=:[!&|?{};+-*%<>~^") or (prev_word in _JS_KEYWORDS_BEFORE_REGEX)
            if is_regex:
                j = i + 1
                in_class = False
                while j < n:
                    ch = src[j]
                    if ch == "\\":
                        j += 2
                        continue
                    if ch == "\n":
                        return None
                    if ch == "[":
                        in_class = True
                    elif ch == "]":
                        in_class = False
                    elif ch == "/" and not in_class:
                        break
                    j += 1
                if j >= n:
                    return None
                blank(i + 1, j)
                j += 1
                while j < n and (src[j].isalnum() or src[j] == "_"):
                    j += 1
                i = j
                prev, prev_word = "a", ""
                continue
        if c in "+-" and i + 1 < n and src[i + 1] == c:
            # `a++ / 2`, `x[i]-- / 2`, `f()++`: postfix -> the result is an operand (a following `/` divides).
            # `++x`, `return --x`: prefix -> still an operator position.
            postfix = prev in ")]" or (prev == "a" and prev_word not in _JS_KEYWORDS_BEFORE_REGEX)
            prev, prev_word = ("a", "") if postfix else (c, "")
            i += 2
            continue
        if c.isalpha() or c in "_$":
            j = i
            while j < n and (src[j].isalnum() or src[j] in "_$"):
                j += 1
            prev_word = src[i:j]
            prev = "a"
            i = j
            continue
        if c == "(":
            paren_ctl.append(prev == "a" and prev_word in _JS_CONTROL_PAREN_KWS)
            prev, prev_word = c, ""
            i += 1
            continue
        if c == ")":
            ctl = paren_ctl.pop() if paren_ctl else False
            prev, prev_word = (";" if ctl else ")"), ""
            i += 1
            continue
        if c == "{":
            brace += 1
        elif c == "}":
            brace -= 1
        if not c.isspace():
            prev = c
            prev_word = ""
        i += 1
    if in_template or tmpl_stack:
        return None
    return "".join(out)


_PAIRS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {")", "]", "}"}


def _match_bracket(mask: str, i: int) -> int:
    """Index of the bracket closing `mask[i]`, or -1 when unbalanced / mismatched."""
    stack: list[str] = []
    for j in range(i, len(mask)):
        ch = mask[j]
        if ch in _PAIRS:
            stack.append(_PAIRS[ch])
        elif ch in _CLOSERS:
            if not stack or stack.pop() != ch:
                return -1
            if not stack:
                return j
    return -1


def _depth0_positions(mask: str, lo: int, hi: int) -> list[int]:
    """Positions in [lo, hi) that are at bracket depth 0 relative to `lo`."""
    out: list[int] = []
    depth = 0
    for j in range(lo, hi):
        ch = mask[j]
        if ch in _PAIRS:
            if depth == 0:
                out.append(j)
            depth += 1
        elif ch in _CLOSERS:
            depth -= 1
        elif depth == 0:
            out.append(j)
    return out


def _read_js_string(src: str, i: int) -> str | None:
    """Decode the string / no-substitution template literal starting at `src[i]` (else None)."""
    q = src[i] if i < len(src) else ""
    if q not in "'\"`":
        return None
    j = i + 1
    buf: list[str] = []
    while j < len(src) and src[j] != q:
        if q == "`" and src[j] == "$" and j + 1 < len(src) and src[j + 1] == "{":
            return None
        if src[j] == "\\" and j + 1 < len(src):
            buf.append({"n": "\n", "t": "\t"}.get(src[j + 1], src[j + 1]))
            j += 2
            continue
        buf.append(src[j])
        j += 1
    return "".join(buf) if j < len(src) else None


@dataclass
class _JsCall:
    kind: str  # "test" | "group" | "skip"
    start: int
    end: int  # exclusive (includes a trailing `;`)
    name: str
    body_lo: int = -1  # group: callback body region (exclusive of braces)
    body_hi: int = -1
    empty: bool = False


def _js_find_calls(src: str, mask: str, lo: int, hi: int) -> list[_JsCall] | None:
    """Find depth-0 `test(...)`, `it(...)`, `test.only(...)`, `describe(...)` calls in [lo, hi).
    Returns None when a call is malformed (unbalanced)."""
    calls: list[_JsCall] = []
    positions = _depth0_positions(mask, lo, hi)
    pos_set = set(positions)
    k = 0
    while k < len(positions):
        i = positions[k]
        ch = mask[i]
        if not (ch.isalpha() or ch in "_$") or (i > 0 and (mask[i - 1].isalnum() or mask[i - 1] in "_$")):
            k += 1
            continue
        j = i
        while j < hi and (mask[j].isalnum() or mask[j] in "_$"):
            j += 1
        word = mask[i:j]
        # previous significant char must not be `.` (method call like `t.test(`)
        p = i - 1
        while p >= 0 and mask[p].isspace():
            p -= 1
        if word not in (_JS_TEST_FNS | _JS_GROUP_FNS) or (p >= 0 and mask[p] == "."):
            while k < len(positions) and positions[k] < j:
                k += 1
            continue
        q = j
        modifier = ""
        while q < hi and mask[q].isspace():
            q += 1
        if q < hi and mask[q] == ".":
            r = q + 1
            while r < hi and mask[r].isspace():
                r += 1
            s0 = r
            while r < hi and (mask[r].isalnum() or mask[r] == "_"):
                r += 1
            modifier = mask[s0:r]
            q = r
            while q < hi and mask[q].isspace():
                q += 1
        if q >= hi or mask[q] != "(" or q not in pos_set:
            while k < len(positions) and positions[k] < j:
                k += 1
            continue
        close = _match_bracket(mask, q)
        if close < 0 or close >= hi:
            return None
        end = close + 1
        e2 = end
        while e2 < hi and mask[e2] in " \t":
            e2 += 1
        if e2 < hi and mask[e2] == ";":
            end = e2 + 1
        # first argument = name
        a = q + 1
        while a < close and src[a].isspace():
            a += 1
        name = _read_js_string(src, a) or ""
        args = _split_args(mask, q + 1, close)
        kind = "group" if word in _JS_GROUP_FNS else "test"
        if modifier in _JS_SKIP_MODIFIERS:
            kind = "skip"
        # A leading `await` (top-level `await test(...)` in ESM) belongs to the call span, so removing a sibling
        # test never leaves a dangling `await` followed by the next statement (a SyntaxError).
        start = i
        b = p
        if b >= lo + 4 and mask[b - 4:b + 1] == "await" and (b - 5 < lo or not (mask[b - 5].isalnum()
                                                                               or mask[b - 5] in "_$.")):
            start = b - 4
        call = _JsCall(kind, start, end, name)
        fn_lo, fn_hi = args[-1] if args else (q + 1, close)
        body_open, expr_lo = _js_callback_body(mask, fn_lo, fn_hi)
        if len(args) < 2:
            call.empty = True
        elif body_open >= 0:
            body_close = _match_bracket(mask, body_open)
            if body_close < 0 or body_close >= fn_hi:
                return None
            call.body_lo, call.body_hi = body_open + 1, body_close
            call.empty = not mask[body_open + 1:body_close].strip()
        elif expr_lo >= 0:
            # `test('x', () => expr)` needs a non-empty expression.
            call.empty = not mask[expr_lo:fn_hi].strip()
        else:
            # `test('x', helperFn)` is a real test.
            call.empty = not mask[fn_lo:fn_hi].strip()
        calls.append(call)
        while k < len(positions) and positions[k] < end:
            k += 1
    return calls


def _js_skip_ws(mask: str, t: int, hi: int) -> int:
    while t < hi and mask[t].isspace():
        t += 1
    return t


def _js_word_at(mask: str, t: int, hi: int) -> str:
    j = t
    while j < hi and (mask[j].isalnum() or mask[j] in "_$"):
        j += 1
    return mask[t:j]


def _js_callback_body(mask: str, lo: int, hi: int) -> tuple[int, int]:
    """Locate the callback in the argument span [lo, hi): `(body_open_brace, -1)` for a block body,
    `(-1, expr_start)` for an expression-bodied arrow, `(-1, -1)` for anything else (e.g. `helperFn`).

    The parameter list is skipped as a balanced `(...)`, so destructured / default-object parameters
    (`({ signal }) => {...}`, `(t = {}) => {...}`, `function ({ a } = {}) {...}`) never mistake a
    parameter brace for the body."""
    t = _js_skip_ws(mask, lo, hi)
    w = _js_word_at(mask, t, hi)
    if w == "async":
        t2 = _js_skip_ws(mask, t + len(w), hi)
        if t2 < hi and (mask[t2] == "(" or mask[t2].isalpha() or mask[t2] in "_$"):
            t, w = t2, _js_word_at(mask, t2, hi)
    if w == "function":
        t = _js_skip_ws(mask, t + len(w), hi)
        if t < hi and mask[t] == "*":
            t = _js_skip_ws(mask, t + 1, hi)
        t = _js_skip_ws(mask, t + len(_js_word_at(mask, t, hi)), hi)  # optional function name
        if t >= hi or mask[t] != "(":
            return -1, -1
        pc = _match_bracket(mask, t)
        if pc < 0 or pc >= hi:
            return -1, -1
        t = _js_skip_ws(mask, pc + 1, hi)
        return (t, -1) if t < hi and mask[t] == "{" else (-1, -1)
    if t < hi and mask[t] == "(":
        pc = _match_bracket(mask, t)
        if pc < 0 or pc >= hi:
            return -1, -1
        t = _js_skip_ws(mask, pc + 1, hi)
    elif w and not w[0].isdigit():
        t = _js_skip_ws(mask, t + len(w), hi)  # single bare parameter `t => ...` (or a plain reference)
    else:
        return -1, -1
    if not mask.startswith("=>", t) or t + 2 > hi:
        return -1, -1
    t = _js_skip_ws(mask, t + 2, hi)
    if t < hi and mask[t] == "{":
        return t, -1
    return -1, t


def _split_args(mask: str, lo: int, hi: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    depth = 0
    start = lo
    for j in range(lo, hi):
        ch = mask[j]
        if ch in _PAIRS:
            depth += 1
        elif ch in _CLOSERS:
            depth -= 1
        elif ch == "," and depth == 0:
            spans.append((start, j))
            start = j + 1
    if mask[start:hi].strip():
        spans.append((start, hi))
    return spans


_JS_TEST_CALL_RE = re.compile(r"(?<![\w$.])(test|it)\s*(\.\s*\w+\s*)?\(")


def _contains_test_call(mask: str, lo: int, hi: int) -> bool:
    return bool(_JS_TEST_CALL_RE.search(mask[lo:hi]))


def split_node_tests(test_source: str) -> list[tuple[str, str]]:
    """Split a `node:test` file into `(test_id, standalone_file)` units.

    Top-level `test()` / `it()` calls become one unit each; `describe()` / `suite()` blocks are kept
    as wrappers, and each nested test becomes a unit with its sibling tests removed (hooks and helpers
    preserved). All imports / requires / helpers outside tests are shared preamble. Removed spans are
    replaced by blank lines, so failure line numbers match the original file. `test.skip` / `test.todo`
    and empty tests are rejected (they would "pass" vacuously). Malformed (unterminated) sources and
    tails are rejected cleanly. Table-driven tests generated in top-level loops (that cannot be split
    soundly) fall back to one whole-file unit.
    """
    src = test_source or ""
    if not src.strip():
        return []
    mask = _js_mask(src)
    if mask is None:
        return []
    top = _js_find_calls(src, mask, 0, len(src))
    if top is None:
        return []
    units: list[tuple[str, int, int]] = []  # (display name, start, end)
    removable: list[tuple[int, int]] = []
    covered: list[tuple[int, int]] = []

    def _walk(calls: list[_JsCall], prefix: str) -> bool:
        for c in calls:
            covered.append((c.start, c.end))
            if c.kind == "skip":
                removable.append((c.start, c.end))
            elif c.kind == "test":
                removable.append((c.start, c.end))
                if not c.empty:
                    units.append((f"{prefix}{c.name}", c.start, c.end))
            else:  # group
                if c.body_lo < 0:
                    continue
                inner = _js_find_calls(src, mask, c.body_lo, c.body_hi)
                if inner is None:
                    return False
                inner_spans = [(x.start, x.end) for x in inner]
                loose = [
                    m.start() for m in _JS_TEST_CALL_RE.finditer(mask, c.body_lo, c.body_hi)
                    if not any(s0 <= m.start() < e0 for s0, e0 in inner_spans)
                ]
                if loose:
                    # Tests generated in a loop / helper inside this group cannot be isolated soundly:
                    # keep the whole group intact as ONE unit (removed from every other unit).
                    removable.append((c.start, c.end))
                    units.append((f"{prefix}{c.name}" if c.name else f"{prefix}group", c.start, c.end))
                    continue
                if not _walk(inner, f"{prefix}{c.name} > " if c.name else prefix):
                    return False
        return True

    if not _walk(top, ""):
        return []

    def _outside_covered(a: int, b: int) -> bool:
        return not any(s <= a and b <= e for s, e in covered)

    # Unsplittable test calls (loops, forEach, IIFEs) outside recognised spans -> whole-file unit.
    stray = [m.start() for m in _JS_TEST_CALL_RE.finditer(mask)]
    if any(_outside_covered(p, p + 1) for p in stray):
        return [("all_tests", src if src.endswith("\n") else src + "\n")] if units or stray else []

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for idx, (disp, s0, e0) in enumerate(units):
        pieces: list[str] = []
        cur = 0
        for s, e in sorted(removable):
            if s == s0 and e == e0:
                continue
            pieces.append(src[cur:s])
            pieces.append("\n" * src.count("\n", s, e))
            cur = e
        pieces.append(src[cur:])
        unit_src = "".join(pieces)
        if not unit_src.endswith("\n"):
            unit_src += "\n"
        tid = _uniq_name("test_" + _sanitize_test_id(disp, f"case_{idx + 1}"), seen)
        out.append((tid, unit_src))
    return out


def extract_js_code_block(llm_output: str) -> str:
    """Extract the JS/TS test file from an LLM response (```js / javascript / mjs / cjs / ts```, an
    unclosed fence from token truncation, or raw code)."""
    text = _strip_think(llm_output or "")
    blocks = [b for _, b in _JS_FENCE_RE.findall(text)]
    if blocks:
        with_tests = [b for b in blocks if re.search(r"(?<![\w$.])(test|it|describe)\s*\(", b)]
        return max(with_tests or blocks, key=len).strip() + "\n"
    m = re.search(r"```[ \t]*(?:javascript|js|mjs|cjs|jsx|node|typescript|ts)?[ \t]*\r?\n(.*)", text,
                  flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


@functools.lru_cache(maxsize=8)
def _node_version(node_path: str) -> tuple[int, int, int] | None:
    try:
        proc = subprocess.run(
            [node_path, "--version"],
            env=toolchain_test_env(Path.cwd()),
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", (proc.stdout or "").strip())
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def _read_package_json(repo_dir: Path) -> dict[str, Any]:
    p = Path(repo_dir) / "package.json"
    if not p.is_file():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


_ESM_SYNTAX_RE = re.compile(r"^\s*(import\s[^(]|import\s*\{|export\s)", flags=re.MULTILINE)
_CJS_SYNTAX_RE = re.compile(r"\brequire\s*\(|\bmodule\.exports\b|\bexports\.\w+\s*=")

_JS_BROKEN_NAME_RE = re.compile(r"^\s*name:\s*'(SyntaxError|ReferenceError|TypeError)'", flags=re.MULTILINE)
_JS_BROKEN_THROWN_RE = re.compile(
    r"^\s*#?\s*(?:Uncaught\s+)?(SyntaxError|ReferenceError|TypeError)(?:\s*\[[A-Z0-9_]+\])?:", flags=re.MULTILINE
)
_JS_BROKEN_SUBSTRINGS: tuple[str, ...] = (
    "ERR_MODULE_NOT_FOUND", "Cannot find module", "ERR_REQUIRE_ESM", "ERR_UNKNOWN_FILE_EXTENSION",
    "ERR_PACKAGE_PATH_NOT_EXPORTED", "TimeoutExpired", "OSError", "testTimeoutFailure", "test timed out",
    "cancelledByParent", "toolchain unavailable",
)
_JS_CLEAN_MARKERS: tuple[str, ...] = (
    "ERR_ASSERTION", "AssertionError", "Missing expected exception", "Expected values to be strictly",
)


class JavaScriptNodeTestAdapter(LanguageAdapter):
    """Node.js >= 18 built-in test runner (`node --test`) with `node:assert/strict`, zero dependencies."""

    language = "javascript"
    display_name = "JavaScript (node --test)"
    code_fence = "javascript"
    source_exts = _JS_TEST_EXTS
    MIN_NODE_MAJOR = 18
    GENERATED_BASENAME = "_apex_generated_spec.test"

    def __init__(self, node_binary: str | None = None) -> None:
        self._node_binary = node_binary

    # ---- detection / availability --------------------------------------------------------------
    def node_path(self) -> str | None:
        return self._node_binary or shutil.which("node")

    def detect_by_command(self, test_cmd: str | Sequence[str]) -> bool:
        cmd = _cmd_str(test_cmd).lower()
        return bool(re.search(r"\bnode(?:\.exe)?\b[^|&;]*--test\b", cmd))

    def detect(self, repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
        repo_dir = Path(repo_dir)
        cmd = _cmd_str(test_cmd).lower()
        if self.detect_by_command(test_cmd):
            return True
        has_pkg = (repo_dir / "package.json").is_file()
        if has_pkg and re.search(r"\b(npm|pnpm|yarn|bun)\s+(run\s+)?test\b", cmd):
            return True
        return any(str(p).lower().endswith(_JS_TEST_EXTS) for p in touched_paths) and (
            has_pkg or bool(self.collect_test_files(repo_dir))
        )

    def available(self) -> bool:
        node = self.node_path()
        if not node:
            return False
        ver = _node_version(node)
        return ver is not None and ver[0] >= self.MIN_NODE_MAJOR

    def unavailable_reason(self) -> str:
        node = self.node_path()
        if not node:
            return "toolchain unavailable: `node` binary not found on PATH"
        ver = _node_version(node)
        if ver is None:
            return "toolchain unavailable: `node --version` failed"
        if ver[0] < self.MIN_NODE_MAJOR:
            return f"toolchain unavailable: Node {ver[0]}.{ver[1]} < {self.MIN_NODE_MAJOR} (no stable `node --test`)"
        return ""

    # ---- module format / context ----------------------------------------------------------------
    def module_format(self, repo_dir: Path) -> str:
        """`esm` when package.json says `"type": "module"` (or tests use `.mjs` / ESM syntax), else `cjs`."""
        pkg = _read_package_json(Path(repo_dir))
        t = str(pkg.get("type") or "").lower()
        if t == "module":
            return "esm"
        if t == "commonjs":
            return "cjs"
        for rel in self.collect_test_files(Path(repo_dir), max_files=4):
            if rel.endswith(".mjs"):
                return "esm"
            if rel.endswith(".cjs"):
                return "cjs"
            try:
                txt = (Path(repo_dir) / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if _ESM_SYNTAX_RE.search(txt):
                return "esm"
            if _CJS_SYNTAX_RE.search(txt):
                return "cjs"
        return "cjs"

    def test_dir(self, repo_dir: Path) -> str:
        repo_dir = Path(repo_dir)
        if (repo_dir / "test").is_dir():
            return "test"
        if (repo_dir / "tests").is_dir():
            return "tests"
        return "test"

    def generated_test_relpath(self, repo_dir: Path, test_source: str = "") -> str:
        """`test/_apex_generated_spec.test.mjs` (ESM) or `.cjs` (CommonJS). The generated file's own syntax
        wins over the repo default (an ESM test can import CommonJS modules; `require` fails in `.mjs`)."""
        fmt = self.module_format(repo_dir)
        if test_source:
            mask = _js_mask(test_source) or test_source
            if _ESM_SYNTAX_RE.search(mask):
                fmt = "esm"
            elif _CJS_SYNTAX_RE.search(mask):
                fmt = "cjs"
        ext = ".mjs" if fmt == "esm" else ".cjs"
        return f"{self.test_dir(repo_dir)}/{self.GENERATED_BASENAME}{ext}"

    def collect_test_files(self, repo_dir: Path, max_files: int = 2) -> list[str]:
        root = Path(repo_dir)
        out: list[str] = []
        pats = [f"{d}*.test{ext}" for d in ("test/", "tests/", "") for ext in _JS_TEST_EXTS]
        pats += [f"{d}*{ext}" for d in ("test/", "tests/") for ext in _JS_TEST_EXTS]
        for pat in pats:
            for p in sorted(root.glob(pat)):
                rel = p.relative_to(root).as_posix()
                if p.is_file() and rel not in out and self.GENERATED_BASENAME not in rel and len(out) < max_files:
                    out.append(rel)
        return out

    def context_files(self, repo_dir: Path) -> list[str]:
        return ["package.json"] if (Path(repo_dir) / "package.json").is_file() else []

    @staticmethod
    def exported_names(source: str) -> list[str]:
        names: list[str] = []
        for pat in (r"export\s+(?:default\s+)?(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)",
                    r"export\s+(?:const|let|var|class)\s+([A-Za-z_$][\w$]*)",
                    r"exports\.([A-Za-z_$][\w$]*)\s*="):
            names += re.findall(pat, source)
        for grp in re.findall(r"export\s*\{([^}]*)\}", source) + re.findall(r"module\.exports\s*=\s*\{([^}]*)\}", source):
            for part in grp.split(","):
                part = part.strip()
                if part:
                    names.append(re.split(r"\s+as\s+|\s*:\s*", part)[-1].strip())
        seen: set[str] = set()
        return [n for n in names if n and not (n in seen or seen.add(n))]

    def context_hints(self, repo_dir: Path, touched_paths: Sequence[str] = ()) -> str:
        repo_dir = Path(repo_dir)
        fmt = self.module_format(repo_dir)
        rel = self.generated_test_relpath(repo_dir)
        lines = [
            "## Node.js Test Harness",
            "- Runtime: Node.js built-in test runner (`node --test`) with `node:assert/strict`; zero third-party dependencies.",
            ("- Module format: ESM (`import { test } from 'node:test'; import assert from 'node:assert/strict';`)."
             if fmt == "esm" else
             "- Module format: CommonJS (`const { test } = require('node:test'); const assert = require('node:assert/strict');`)."),
            f"- Your test file will be saved as `{rel}`; import the code under test RELATIVE to that location.",
        ]
        for tp in touched_paths:
            if not str(tp).lower().endswith(_JS_TEST_EXTS):
                continue
            p = repo_dir / tp
            if not p.is_file():
                continue
            exports = self.exported_names(p.read_text(encoding="utf-8", errors="replace"))
            imp = os.path.relpath(p, repo_dir / Path(rel).parent).replace("\\", "/")
            if not imp.startswith("."):
                imp = "./" + imp
            if fmt == "esm":
                stmt = f"import {{ {', '.join(exports) or '...'} }} from '{imp}';"
            else:
                stmt = f"const {{ {', '.join(exports) or '...'} }} = require('{imp}');"
            lines.append(f"- `{tp}` exports: {', '.join(exports) or '(none detected)'} -> `{stmt}`")
        return "\n".join(lines) + "\n"

    # ---- test synthesis plumbing ----------------------------------------------------------------
    def extract_test_code(self, llm_output: str) -> str:
        return extract_js_code_block(llm_output)

    def split_tests(self, test_source: str) -> list[tuple[str, str]]:
        return split_node_tests(test_source)

    def check_syntax(self, path: str, content: str, repo_dir: Path | None = None) -> bool:
        """`node --check` the content. Module format: the extension for `.mjs` / `.cjs`; for `.js` the
        content's own syntax (ESM `import`/`export` vs CommonJS `require`/`module.exports`), else the repo's
        package.json `type`, else CommonJS. (Sniffing the content matters when no `repo_dir` is known: an
        ESM `.js` repair must not be rejected as a CommonJS syntax error.)"""
        node = self.node_path()
        if not node:
            return True  # cannot check: let execution decide
        ext = Path(path).suffix.lower()
        if ext == ".js":
            masked = _js_mask(content) or content
            if _ESM_SYNTAX_RE.search(masked):
                ext = ".mjs"
            elif _CJS_SYNTAX_RE.search(masked):
                ext = ".cjs"
            else:
                ext = ".mjs" if (repo_dir is not None and self.module_format(repo_dir) == "esm") else ".cjs"
        with tempfile.TemporaryDirectory(prefix="apex_js_chk_") as td:
            f = Path(td) / f"check{ext}"
            f.write_text(content, encoding="utf-8", newline="\n")
            rc, _, timed_out = run_process_tree([node, "--check", str(f)], cwd=Path(td), timeout_s=20.0)
        return rc == 0 and not timed_out

    def parse_repair_response(self, text: str, allowed_paths: set[str] | frozenset[str]) -> dict[str, str] | None:
        repaired = parse_cegis_repair_response(text, allowed_paths)
        if repaired is None and len(allowed_paths) == 1:
            body = _strip_think(text or "")
            blocks = [b for lang, b in _JS_FENCE_RE.findall(body) if lang]
            if blocks:
                repaired = {next(iter(allowed_paths)): max(blocks, key=len).strip() + "\n"}
        if not repaired:
            return None
        for path, content in repaired.items():
            if path.lower().endswith(_JS_TEST_EXTS) and not self.check_syntax(path, content):
                return None
        return repaired

    # ---- execution --------------------------------------------------------------------------------
    def run_single_test(self, repo_dir, edits, test_name, test_source, *, timeout_s: float = 8.0) -> TestOutcome:
        node = self.node_path()
        if not node or not self.available():
            return TestOutcome(test_name, False, f"OSError: {self.unavailable_reason() or 'node unavailable'}", test_source)
        with tempfile.TemporaryDirectory(prefix="repo_apex_js_") as td:
            work = Path(td).resolve()
            materialize_isolated_checkout(Path(repo_dir), work, edits)
            nm = Path(repo_dir) / "node_modules"
            if nm.is_dir():
                _link_dir(nm.resolve(), work / "node_modules")
            rel = self.generated_test_relpath(Path(repo_dir), test_source)
            tfile = work / rel
            tfile.parent.mkdir(parents=True, exist_ok=True)
            tfile.write_text(test_source, encoding="utf-8", newline="\n")
            env = toolchain_test_env(work)
            env.pop("NODE_OPTIONS", None)
            env["NODE_NO_WARNINGS"] = "1"
            env["NO_COLOR"] = "1"
            env["FORCE_COLOR"] = "0"
            inner_ms = max(500, int(timeout_s * 1000) - 750)
            rc, out, timed_out = run_process_tree(
                [node, "--test", "--test-reporter=tap", f"--test-timeout={inner_ms}", rel],
                cwd=work, timeout_s=timeout_s, env=env,
            )
        if timed_out:
            return TestOutcome(test_name, False, f"TimeoutExpired ({timeout_s}s)", test_source)
        if rc == 127 and out.startswith("OSError"):
            return TestOutcome(test_name, False, out, test_source)
        passed = (
            rc == 0
            and re.search(r"^# pass [1-9]", out, flags=re.MULTILINE) is not None
            and re.search(r"^# fail 0\s*$", out, flags=re.MULTILINE) is not None
            and re.search(r"^# cancelled [1-9]", out, flags=re.MULTILINE) is None
        )
        return TestOutcome(test_name, passed, "" if passed else condense_tap_failure(out, (work, Path(repo_dir))),
                           test_source)

    def is_clean_spec_assertion_failure(self, outcome: TestOutcome) -> bool:
        """True ONLY for clean assertion failures (`AssertionError` / `ERR_ASSERTION`, `Missing expected
        exception`, `Expected values to be strictly ...`). Broken tests (`SyntaxError`, `ReferenceError`,
        `TypeError` thrown by the test itself or at load, missing modules, timeouts, OS errors) are excluded.
        Error-kind detection uses the TAP YAML `name:` field / thrown-error lines, so an assertion MESSAGE
        that merely mentions a class (`Missing expected exception (TypeError).`) stays clean."""
        if outcome.passed:
            return False
        tb = outcome.traceback_excerpt or ""
        if not tb.strip():
            return False
        if _JS_BROKEN_NAME_RE.search(tb) or _JS_BROKEN_THROWN_RE.search(tb):
            return False
        if any(s in tb for s in _JS_BROKEN_SUBSTRINGS):
            return False
        return any(m in tb for m in _JS_CLEAN_MARKERS)

    def prompts(self, repo_dir: Path | None = None) -> LanguagePrompts:
        return LanguagePrompts(JS_SPEC_TEST_GEN_PROMPT, JS_METAMORPHIC_PROPERTY_TEST_PROMPT,
                               JS_DIFFERENTIAL_TEST_GEN_PROMPT, JS_CEGIS_REPAIR_SYSTEM_PROMPT)


_TAP_DROP_KEYS = ("duration_ms:", "location:", "type:", "exitCode:", "signal:")
_TAP_SUMMARY_RE = re.compile(r"(tests|suites|pass|skipped|todo|duration_ms) \d")


def condense_tap_failure(out: str, roots: Sequence[Path] = (), max_chars: int = 1600) -> str:
    """Reduce `node --test --test-reporter=tap` output to the failure evidence a CEGIS repairer and the
    clean-assertion classifier need: load-time diagnostics (`# SyntaxError: ...`), and for each failing
    subtest its `error` / `code` / `name` / `expected` / `actual` / `operator` fields. Stack frames,
    durations and absolute temp paths are dropped (no host paths leak into reports or prompts)."""
    keep: list[str] = []
    in_stack = False
    stack_indent = 0
    for line in (out or "").splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if in_stack:
            if stripped and indent > stack_indent:
                continue
            in_stack = False
        if stripped.startswith("stack:"):
            in_stack, stack_indent = True, indent
            continue
        if stripped.startswith("#"):
            body = stripped[1:].strip()
            if body.startswith(("at ", "Node.js v", "Subtest:")) or _TAP_SUMMARY_RE.match(body):
                continue
            keep.append(stripped)
            continue
        if stripped.startswith(("TAP version", "1..", "ok ", "...", "---")) or stripped.startswith(_TAP_DROP_KEYS):
            continue
        if stripped:
            keep.append(line.rstrip())
    text = "\n".join(keep)
    for root in roots:
        r = str(Path(root).resolve())
        for form in (r.replace("\\", "\\\\"), r, Path(r).as_posix(), "file:///" + Path(r).as_posix()):
            text = text.replace(form, "<repo>")
    text = re.sub(r"file:///[^\s'\")]+", "<path>", text)
    return text.strip()[-max_chars:] or _tail(out, max_chars)


def _link_dir(src: Path, dst: Path) -> bool:
    """Expose an existing dependency dir read-only-by-convention (symlink, else Windows junction)."""
    try:
        os.symlink(src, dst, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(src), str(dst))
            return True
        except (ImportError, OSError):
            pass
    return False


# --------------------------------------------------------------------------------------------------
# Go / `go test`
# --------------------------------------------------------------------------------------------------

GO_SPEC_TEST_GEN_PROMPT = """You are an independent QA engineer writing edge-case Go tests strictly from the Issue / Specification and the pre-edit base repository context.
You have NOT seen any candidate implementation. Write ONE `_test.go` file (same package as the code under test) containing 8 to 12 small, fast, independent `func TestXxx(t *testing.T)` functions covering boundaries, ordering / tie-breaking rules and every documented error contract.
Rules: standard library only (`testing`, `errors`, `reflect`, ...); no t.Parallel(); deterministic; never invent unspecified behavior.
Return ONLY a single ```go ... ``` code block containing the complete test file.
"""
GO_METAMORPHIC_PROPERTY_TEST_PROMPT = """You are a formal-methods engineer writing property-based / metamorphic Go tests strictly from the Issue / Specification and base repository context.
Write ONE `_test.go` file with 6 to 10 `func TestPropXxx(t *testing.T)` functions using `math/rand` with a fixed seed (rand.New(rand.NewSource(1))): postcondition oracles, small-N brute-force references and round-trip / permutation identities.
Rules: standard library only; deterministic; never invent unspecified behavior. Return ONLY a single ```go ... ``` code block.
"""
GO_DIFFERENTIAL_TEST_GEN_PROMPT = """Two anonymous Go implementations pass the public `go test` suite but differ on the lines in the unified diff below.
Strictly from the Issue / Specification, write 6 to 10 `func TestDiffXxx(t *testing.T)` functions targeting the exact inputs where they differ. Standard library only.
Return ONLY a single ```go ... ``` code block containing the complete `_test.go` file.
"""
GO_CEGIS_REPAIR_SYSTEM_PROMPT = """You are a surgical CEGIS debugger for a Go repository. Given the specification, the current modified Go files (passing the public suite) and failing independent tests with `go test` output, fix ONLY real bugs with GENERAL algorithmic changes (never special-case test literals).
Output `NO_BUG`, or ONLY a JSON object `{"files": {"path/file.go": "...complete file..."}}`.
"""

_GO_TEST_FUNC_RE = re.compile(r"func\s+(Test[A-Z0-9_]\w*|Test)\s*\(\s*\w+\s+\*testing\.T\s*\)")


def _c_like_mask(src: str, *, raw_backtick: bool, rust: bool = False) -> str | None:
    """Mask comments / strings / char literals for Go (`raw_backtick`) and Rust (`rust`)."""
    out = list(src)
    n = len(src)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    i = 0
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth, j = 1, i + 2
            while j < n and depth:
                if rust and src.startswith("/*", j):
                    depth += 1
                    j += 2
                    continue
                if src.startswith("*/", j):
                    depth -= 1
                    j += 2
                    continue
                j += 1
            if depth:
                return None
            blank(i, j)
            i = j
            continue
        if rust and c in "rb" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            m = re.match(r"b?r(#*)\"", src[i:])
            if m:
                hashes = m.group(1)
                term = '"' + hashes
                j = src.find(term, i + len(m.group(0)))
                if j < 0:
                    return None
                blank(i + len(m.group(0)), j)
                i = j + len(term)
                continue
            if c == "b" and i + 1 < n and src[i + 1] in "\"'":
                i += 1
                c = src[i]
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "\n" and not rust:
                    return None
                j += 1
            if j >= n:
                return None
            blank(i + 1, j)
            i = j + 1
            continue
        if raw_backtick and c == "`":
            j = src.find("`", i + 1)
            if j < 0:
                return None
            blank(i + 1, j)
            i = j + 1
            continue
        if c == "'":
            if rust:
                if i + 1 < n and src[i + 1] == "\\":
                    j = src.find("'", i + 2)
                    if j < 0:
                        return None
                    blank(i + 1, j)
                    i = j + 1
                    continue
                if i + 2 < n and src[i + 2] == "'":
                    blank(i + 1, i + 2)
                    i += 3
                    continue
                i += 1  # lifetime / label
                continue
            j = i + 1
            while j < n and src[j] != "'":
                if src[j] == "\\":
                    j += 2
                    continue
                j += 1
            if j >= n:
                return None
            blank(i + 1, j)
            i = j + 1
            continue
        i += 1
    return "".join(out)


def _go_import_name(path: str, alias: str) -> str:
    if alias:
        return alias
    parts = path.strip('"').split("/")
    last = parts[-1]
    if re.fullmatch(r"v\d+", last) and len(parts) >= 2:
        last = parts[-2]
    last = re.sub(r"\.v\d+$", "", last)
    return last.replace("-", "_").split(".")[-1]


def split_go_tests(test_source: str) -> list[tuple[str, str]]:
    """Split a Go `_test.go` file into one file per `func TestXxx(t *testing.T)`.

    Keeps the package clause, helper functions / types / vars and imports as preamble, and drops imports
    that the resulting unit no longer references (Go rejects unused imports at compile time)."""
    src = test_source or ""
    mask = _c_like_mask(src, raw_backtick=True)
    if mask is None or not re.search(r"^\s*package\s+\w+", mask, flags=re.MULTILINE):
        return []
    funcs: list[tuple[str | None, int, int]] = []  # (test name or None, start, end)
    import_spans: list[tuple[int, int]] = []
    for m in re.finditer(r"^(func|import)\b", mask, flags=re.MULTILINE):
        start = m.start()
        if m.group(1) == "import":
            k = m.end()
            while k < len(mask) and mask[k] in " \t":
                k += 1
            if k < len(mask) and mask[k] == "(":
                close = _match_bracket(mask, k)
                if close < 0:
                    return []
                import_spans.append((start, close + 1))
            else:
                eol = mask.find("\n", k)
                import_spans.append((start, len(mask) if eol < 0 else eol))
            continue
        # find body `{` at paren depth 0 after the signature
        k, depth = m.end(), 0
        while k < len(mask):
            ch = mask[k]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif ch == "{" and depth == 0:
                break
            k += 1
        if k >= len(mask):
            return []
        close = _match_bracket(mask, k)
        if close < 0:
            return []
        header = src[start:k]
        tm = _GO_TEST_FUNC_RE.match(header)
        funcs.append((tm.group(1) if tm else None, start, close + 1))
    tests = [(nm, s, e) for nm, s, e in funcs if nm]
    if not tests:
        return []
    imports: list[tuple[str, str]] = []  # (alias, path)
    for s, e in import_spans:
        body = src[s:e]
        for am in re.finditer(r"(?:^|[\s(])(?:([A-Za-z_][\w]*|\.|_)\s+)?(\"[^\"]+\")", body[len("import"):]):
            imports.append((am.group(1) or "", am.group(2)))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, s0, e0 in tests:
        pieces: list[str] = []
        cur = 0
        drop = sorted([(s, e) for _, s, e in tests if (s, e) != (s0, e0)] + import_spans)
        for s, e in drop:
            pieces.append(src[cur:s])
            cur = e
        pieces.append(src[cur:])
        body = "".join(pieces)
        body_mask = _c_like_mask(body, raw_backtick=True) or body
        kept = [(a, p) for a, p in imports
                if a in ("_", ".") or re.search(rf"\b{re.escape(_go_import_name(p, a))}\s*\.", body_mask)]
        imp_block = ""
        if kept:
            imp_block = "import (\n" + "".join(f"\t{(a + ' ') if a else ''}{p}\n" for a, p in kept) + ")\n"
        pm = re.search(r"^\s*package\s+\w+[^\n]*\n", body, flags=re.MULTILINE)
        if pm:
            unit = body[:pm.end()] + ("\n" + imp_block if imp_block else "") + body[pm.end():]
        else:
            unit = imp_block + body
        unit = re.sub(r"\n{3,}", "\n\n", unit)
        out.append((_uniq_name(name, seen), unit if unit.endswith("\n") else unit + "\n"))
    return out


_GO_BROKEN_MARKERS: tuple[str, ...] = (
    "[build failed]", "build failed", "undefined:", "syntax error", "cannot use", "imported and not used",
    "declared and not used", "panic:", "TimeoutExpired", "OSError", "no test files", "toolchain unavailable",
    "[setup failed]", "cannot find package", "not enough arguments", "too many arguments", "no required module",
)


class GoTestAdapter(LanguageAdapter):
    language = "go"
    display_name = "Go (go test)"
    code_fence = "go"
    source_exts = (".go",)

    def __init__(self, go_binary: str | None = None) -> None:
        self._go = go_binary

    def go_path(self) -> str | None:
        return self._go or shutil.which("go")

    def detect_by_command(self, test_cmd: str | Sequence[str]) -> bool:
        return bool(re.search(r"\bgo(?:\.exe)?\s+test\b", _cmd_str(test_cmd).lower()))

    def detect(self, repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
        if self.detect_by_command(test_cmd):
            return True
        return (Path(repo_dir) / "go.mod").is_file() and any(str(p).endswith(".go") for p in touched_paths)

    def available(self) -> bool:
        return self.go_path() is not None

    def unavailable_reason(self) -> str:
        return "" if self.available() else "toolchain unavailable: `go` binary not found on PATH"

    def collect_test_files(self, repo_dir: Path, max_files: int = 2) -> list[str]:
        root = Path(repo_dir)
        out = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*_test.go"))
               if ".git" not in p.parts and "vendor" not in p.parts and "apex_generated" not in p.name]
        return out[:max_files]

    def context_files(self, repo_dir: Path) -> list[str]:
        return ["go.mod"] if (Path(repo_dir) / "go.mod").is_file() else []

    def extract_test_code(self, llm_output: str) -> str:
        text = _strip_think(llm_output or "")
        blocks = re.findall(r"```[ \t]*(?:go|golang)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            return max(blocks, key=len).strip() + "\n"
        return text.strip() + "\n"

    def split_tests(self, test_source: str) -> list[tuple[str, str]]:
        return split_go_tests(test_source)

    def run_single_test(self, repo_dir, edits, test_name, test_source, *, timeout_s: float = 60.0) -> TestOutcome:
        go = self.go_path()
        if not go:
            return TestOutcome(test_name, False, f"OSError: {self.unavailable_reason()}", test_source)
        fm = _GO_TEST_FUNC_RE.search(test_source)
        pm = re.search(r"^\s*package\s+(\w+)", test_source, flags=re.MULTILINE)
        if not fm or not pm:
            return TestOutcome(test_name, False, "syntax error: no package clause or TestXxx function", test_source)
        pkg = pm.group(1).removesuffix("_test")
        with tempfile.TemporaryDirectory(prefix="repo_apex_go_") as td:
            work = Path(td).resolve()
            materialize_isolated_checkout(Path(repo_dir), work, edits)
            target = work
            for p in sorted(work.rglob("*.go")):
                txt = p.read_text(encoding="utf-8", errors="replace")
                if re.search(rf"^\s*package\s+{re.escape(pkg)}\b", txt, flags=re.MULTILINE):
                    target = p.parent
                    break
            (target / "apex_generated_spec_test.go").write_text(test_source, encoding="utf-8", newline="\n")
            rel = "./" + target.relative_to(work).as_posix() if target != work else "."
            rc, out, timed_out = run_process_tree(
                [go, "test", "-count=1", "-run", f"^{fm.group(1)}$", rel], cwd=work, timeout_s=timeout_s,
                env=toolchain_test_env(work),
            )
        if timed_out:
            return TestOutcome(test_name, False, f"TimeoutExpired ({timeout_s}s)", test_source)
        return TestOutcome(test_name, rc == 0, "" if rc == 0 else _tail(out), test_source)

    def is_clean_spec_assertion_failure(self, outcome: TestOutcome) -> bool:
        if outcome.passed:
            return False
        tb = outcome.traceback_excerpt or ""
        if not tb.strip() or any(m in tb for m in _GO_BROKEN_MARKERS):
            return False
        return "--- FAIL" in tb

    def prompts(self, repo_dir: Path | None = None) -> LanguagePrompts:
        return LanguagePrompts(GO_SPEC_TEST_GEN_PROMPT, GO_METAMORPHIC_PROPERTY_TEST_PROMPT,
                               GO_DIFFERENTIAL_TEST_GEN_PROMPT, GO_CEGIS_REPAIR_SYSTEM_PROMPT)


# --------------------------------------------------------------------------------------------------
# Rust / `cargo test`
# --------------------------------------------------------------------------------------------------

RUST_SPEC_TEST_GEN_PROMPT = """You are an independent QA engineer writing edge-case Rust integration tests strictly from the Issue / Specification and the pre-edit base repository context.
You have NOT seen any candidate implementation. Write ONE integration test file (saved as `tests/apex_generated_spec.rs`, importing the crate by name) containing 8 to 12 small, fast `#[test] fn ...()` functions covering boundaries, ordering rules and every documented error contract (`#[should_panic]` or `assert!(matches!(..., Err(_)))`).
Rules: std only; deterministic; never invent unspecified behavior. Return ONLY a single ```rust ... ``` code block.
"""
RUST_METAMORPHIC_PROPERTY_TEST_PROMPT = """You are a formal-methods engineer writing property-based / metamorphic Rust integration tests strictly from the Issue / Specification.
Write ONE file with 6 to 10 `#[test] fn prop_...()` functions using a tiny inline xorshift PRNG with a fixed seed: postcondition oracles, small-N brute-force references and round-trip identities.
Rules: std only; deterministic. Return ONLY a single ```rust ... ``` code block.
"""
RUST_DIFFERENTIAL_TEST_GEN_PROMPT = """Two anonymous Rust implementations pass the public `cargo test` suite but differ on the lines in the unified diff below.
Strictly from the Issue / Specification, write 6 to 10 `#[test] fn diff_...()` integration tests targeting the exact inputs where they differ. std only.
Return ONLY a single ```rust ... ``` code block.
"""
RUST_CEGIS_REPAIR_SYSTEM_PROMPT = """You are a surgical CEGIS debugger for a Rust crate. Given the specification, the current modified Rust files (passing the public suite) and failing independent tests with `cargo test` output, fix ONLY real bugs with GENERAL algorithmic changes (never special-case test literals).
Output `NO_BUG`, or ONLY a JSON object `{"files": {"src/lib.rs": "...complete file..."}}`.
"""


def split_rust_tests(test_source: str) -> list[tuple[str, str]]:
    """Split a Rust test file into one unit per `#[test] fn name()` (top level or inside `mod`).

    Sibling tests (with their attributes) are removed from each unit; `use` items, helpers and `mod`
    wrappers are preserved. `#[ignore]` tests are dropped. Unit ids are the `mod::path::name`."""
    src = test_source or ""
    mask = _c_like_mask(src, raw_backtick=False, rust=True)
    if mask is None:
        return []
    tests: list[tuple[str, int, int]] = []
    for m in re.finditer(r"#\s*\[\s*test\s*\]", mask):
        a_start = m.start()
        # include contiguous attributes before `#[test]`
        while True:
            prev = mask.rfind("\n", 0, a_start)
            line_start = mask.rfind("\n", 0, prev) + 1 if prev > 0 else 0
            line = mask[line_start:prev].strip() if prev > 0 else ""
            if line.startswith("#[") and line.endswith("]"):
                a_start = line_start
            else:
                break
        fm = re.compile(r"(?:\s*#\s*\[[^\]]*\])*\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)").match(mask, m.end())
        if not fm:
            continue
        brace = mask.find("{", fm.end())
        if brace < 0:
            return []
        close = _match_bracket(mask, brace)
        if close < 0:
            return []
        attrs = mask[a_start:fm.start(1)]
        # qualified path via enclosing `mod name {` blocks
        mods: list[str] = []
        for mm in re.finditer(r"\bmod\s+([A-Za-z_]\w*)\s*\{", mask[:a_start]):
            ob = mm.end() - 1
            cb = _match_bracket(mask, ob)
            if cb < 0 or cb > close:
                mods.append(mm.group(1))
        name = "::".join(mods + [fm.group(1)])
        tests.append((name if not re.search(r"#\s*\[\s*ignore", attrs) else "", a_start, close + 1))
    runnable = [(n, s, e) for n, s, e in tests if n]
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, s0, e0 in runnable:
        pieces: list[str] = []
        cur = 0
        for _, s, e in sorted(tests, key=lambda t: t[1]):
            if (s, e) == (s0, e0):
                continue
            pieces.append(src[cur:s])
            pieces.append("\n" * src.count("\n", s, e))
            cur = e
        pieces.append(src[cur:])
        unit = "".join(pieces)
        out.append((_uniq_name(name, seen), unit if unit.endswith("\n") else unit + "\n"))
    return out


_RUST_BROKEN_MARKERS: tuple[str, ...] = (
    "error[E", "could not compile", "error: could not", "TimeoutExpired", "OSError", "toolchain unavailable",
    "called `Option::unwrap()` on a `None` value", "called `Result::unwrap()` on an `Err` value",
    "no test target named",
)


class RustCargoAdapter(LanguageAdapter):
    language = "rust"
    display_name = "Rust (cargo test)"
    code_fence = "rust"
    source_exts = (".rs",)

    def __init__(self, cargo_binary: str | None = None) -> None:
        self._cargo = cargo_binary

    def cargo_path(self) -> str | None:
        return self._cargo or shutil.which("cargo")

    def detect_by_command(self, test_cmd: str | Sequence[str]) -> bool:
        return bool(re.search(r"\bcargo(?:\.exe)?\s+(?:\+\S+\s+)?test\b", _cmd_str(test_cmd).lower()))

    def detect(self, repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
        if self.detect_by_command(test_cmd):
            return True
        return (Path(repo_dir) / "Cargo.toml").is_file() and any(str(p).endswith(".rs") for p in touched_paths)

    def available(self) -> bool:
        return self.cargo_path() is not None

    def unavailable_reason(self) -> str:
        return "" if self.available() else "toolchain unavailable: `cargo` binary not found on PATH"

    def collect_test_files(self, repo_dir: Path, max_files: int = 2) -> list[str]:
        root = Path(repo_dir)
        return [p.relative_to(root).as_posix() for p in sorted(root.glob("tests/*.rs"))
                if "apex_generated" not in p.name][:max_files]

    def context_files(self, repo_dir: Path) -> list[str]:
        return ["Cargo.toml"] if (Path(repo_dir) / "Cargo.toml").is_file() else []

    def extract_test_code(self, llm_output: str) -> str:
        text = _strip_think(llm_output or "")
        blocks = re.findall(r"```[ \t]*(?:rust|rs)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            return max(blocks, key=len).strip() + "\n"
        return text.strip() + "\n"

    def split_tests(self, test_source: str) -> list[tuple[str, str]]:
        return split_rust_tests(test_source)

    def run_single_test(self, repo_dir, edits, test_name, test_source, *, timeout_s: float = 120.0) -> TestOutcome:
        cargo = self.cargo_path()
        if not cargo:
            return TestOutcome(test_name, False, f"OSError: {self.unavailable_reason()}", test_source)
        units = split_rust_tests(test_source)
        if not units:
            return TestOutcome(test_name, False, "error[E0000]: no #[test] function in unit", test_source)
        qual = units[0][0]
        with tempfile.TemporaryDirectory(prefix="repo_apex_rs_") as td:
            work = Path(td).resolve()
            materialize_isolated_checkout(Path(repo_dir), work, edits)
            tdir = work / "tests"
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "apex_generated_spec.rs").write_text(test_source, encoding="utf-8", newline="\n")
            rc, out, timed_out = run_process_tree(
                [cargo, "test", "--quiet", "--test", "apex_generated_spec", "--", "--exact", qual],
                cwd=work, timeout_s=timeout_s, env=toolchain_test_env(work),
            )
        if timed_out:
            return TestOutcome(test_name, False, f"TimeoutExpired ({timeout_s}s)", test_source)
        return TestOutcome(test_name, rc == 0, "" if rc == 0 else _tail(out), test_source)

    def is_clean_spec_assertion_failure(self, outcome: TestOutcome) -> bool:
        if outcome.passed:
            return False
        tb = outcome.traceback_excerpt or ""
        if not tb.strip() or any(m in tb for m in _RUST_BROKEN_MARKERS):
            return False
        return ("panicked at" in tb and "assertion" in tb) or "did not panic as expected" in tb

    def prompts(self, repo_dir: Path | None = None) -> LanguagePrompts:
        return LanguagePrompts(RUST_SPEC_TEST_GEN_PROMPT, RUST_METAMORPHIC_PROPERTY_TEST_PROMPT,
                               RUST_DIFFERENTIAL_TEST_GEN_PROMPT, RUST_CEGIS_REPAIR_SYSTEM_PROMPT)


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------

ADAPTER_CLASSES: dict[str, type[LanguageAdapter]] = {
    "python": PythonPytestAdapter,
    "javascript": JavaScriptNodeTestAdapter,
    "go": GoTestAdapter,
    "rust": RustCargoAdapter,
}
_LANGUAGE_ALIASES = {"py": "python", "js": "javascript", "node": "javascript", "nodejs": "javascript",
                     "golang": "go", "rs": "rust", "cargo": "rust"}


def get_language_adapter(language: str) -> LanguageAdapter:
    key = (language or "").strip().lower()
    key = _LANGUAGE_ALIASES.get(key, key)
    if key not in ADAPTER_CLASSES:
        raise ValueError(f"unknown language {language!r}; expected one of {sorted(ADAPTER_CLASSES)}")
    return ADAPTER_CLASSES[key]()


def select_language_adapter(
    repo_dir: Path | str,
    test_cmd: str | Sequence[str],
    touched_paths: Sequence[str],
) -> LanguageAdapter | None:
    """Pick the adapter for a repository: explicit test command first (pytest / node --test / go test /
    cargo test), then repository manifests + touched file extensions. Returns None when nothing matches."""
    repo = Path(repo_dir)
    adapters = [cls() for cls in ADAPTER_CLASSES.values()]
    for ad in adapters:
        if ad.detect_by_command(test_cmd):
            return ad
    for ad in adapters:
        if ad.detect(repo, test_cmd, touched_paths):
            return ad
    return None
