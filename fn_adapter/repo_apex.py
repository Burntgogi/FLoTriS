"""Generic Git Repository APEX Verification Engine (Production Tool).

Generalizes the APEX CodeT + Metamorphic Property + Behavioral Differential + Pareto-Gated CEGIS
pipeline from benchmark fixtures (`RealisticTask`) to ANY real Git repository and test command
(`pytest`, `npm test`, `go test ./...`, `cargo test`, `python -m unittest`, etc.):

  1. Strict Isolation: materializes every candidate patch (file map or unified diff) in a disposable
     temp checkout excluding `.git`/caches — NEVER mutates the live repository unless explicitly applied.
  2. Strict Path Security: rejects absolute paths, `..` traversal, `.git/` targets, and symlink escapes.
  3. Public-Pass Dominance: runs the repository's real `test_cmd` against every candidate first.
  4. Zero-Leakage Independent Verification: synthesizes edge-case & metamorphic/property tests strictly
     from `issue` (PR description / bug report / spec) + pre-edit base files + existing test file(s)
     (never showing candidate diffs during synthesis).
  5. CodeT Validity Filter + Differential Unified-Diff Tie-Breaker + Strict Pareto Superset CEGIS Repair.
  6. Anti-hardcoding CEGIS gate: repairs that memorise failing-test literals (lookup tables, literal
     equality branches) are rejected with `reason="rejected_hardcoding_overfit"`.
  7. Model-agnostic payloads via `BackendCapabilities` (`--backend-family` or inferred from `--model`):
     non-looped backends (e.g. Qwen4 MoE) never receive `loop_passes`/`super_scale`/`loop_cd_omega`.
  8. Usable via Python API (`verify_repo_candidates`), CLI (`python -m fn_adapter.repo_apex`), or live
     HTTP (`POST /fn-proxy/apex-repo-verify` in `proxy_server.py`).
  9. Multi-language via `language_adapters.LanguageAdapter`: Python (`pytest`), JavaScript (Node >= 18
     `node --test`, ESM/CJS, zero dependencies), Go (`go test`) and Rust (`cargo test`). The full
     pipeline runs whenever an adapter matches AND its toolchain exists on the host; otherwise strict
     public-pass dominance (`generic_test_cmd_passed_*`) with `adapter_status` explaining why.
 10. Exact LLM token accounting (`token_usage`: prompt / completion / total tokens + `llm_calls`) across
     Spec / Meta / Diff / CEGIS calls, from the OpenAI `usage` block.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import re
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from ._fast_worker import run_in_worker
from .anti_hardcoding import check_cegis_hardcoding_overfit
from .backend_capabilities import (
    KNOWN_FAMILIES,
    BackendCapabilities,
    infer_backend_capabilities,
    sanitize_chat_payload,
)
from .cross_verify_plugin import (
    CEGIS_REPAIR_SYSTEM_PROMPT,
    DEFAULT_CEGIS_MAX_TOKENS,
    DIFFERENTIAL_TEST_GEN_PROMPT,
    METAMORPHIC_PROPERTY_TEST_PROMPT,
    SPEC_TEST_GEN_PROMPT,
    TestOutcome,
    _post_chat_completion,
    build_candidate_unified_diff,
    combine_split_test_suites,
    evaluate_pareto_cegis_acceptance,
    extract_python_code_block,
    parse_cegis_repair_response,
    split_pytest_functions,
)
from .language_adapters import (
    ADAPTER_CLASSES,
    LanguageAdapter,
    PythonPytestAdapter,
    get_language_adapter,
    select_language_adapter,
)

_IGNORE_DIRS: frozenset[str] = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", ".venv", "venv", "dist", "build", "target", ".tox",
})


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    exit_code: int
    output: str
    elapsed_s: float


@dataclass(frozen=True)
class RepoCandidate:
    name: str
    edits: dict[str, str] = field(default_factory=dict)
    unified_diff: str = ""


@dataclass(frozen=True)
class RepoApexResult:
    chosen_name: str
    chosen_index: int
    chosen_edits: dict[str, str]
    chosen_public_ok: bool
    reason: str
    total_generated_tests: int
    valid_tests: int
    scores_by_name: dict[str, int]
    public_results: dict[str, dict[str, Any]]
    differential: dict[str, Any]
    cegis: dict[str, Any]
    wall_s: float
    # Backward-compatible additions (Phase B): the adapter language that verified the candidates
    # (`python`, `javascript`, `go`, `rust`, or `generic` when no adapter / toolchain applied), exact
    # LLM token usage across Spec / Meta / Diff / CEGIS calls, and the adapter selection status.
    language: str = "python"
    token_usage: dict[str, int] = field(default_factory=lambda: new_token_usage())
    adapter_status: str = "ok"
    # sha256 (hex) of every touched repo file as it was when verification materialized it (None when
    # the file did not exist). `apply_edits_to_repo(..., expected_base_hashes=...)` refuses to write
    # when any target changed since (concurrent user edit / TOCTOU).
    base_hashes: dict[str, str | None] = field(default_factory=dict)


TOKEN_USAGE_KEYS: tuple[str, ...] = ("prompt_tokens", "completion_tokens", "total_tokens", "llm_calls")


def new_token_usage() -> dict[str, int]:
    return {k: 0 for k in TOKEN_USAGE_KEYS}


_GIT_SHORTNAME_RE = re.compile(r"^git~\d+$", flags=re.IGNORECASE)


def validate_rel_path(rel_path: str) -> PurePosixPath:
    """Reject absolute paths, parent traversal, `.git` internals, NUL bytes, and empty/dot paths.

    Windows aliasing is rejected too, so a path cannot reach `.git` (or a different file) through
    NTFS name normalization: any `:` in a segment (alternate data streams such as `m.py:stream` or
    `.git::$INDEX_ALLOCATION`), segments ending in a dot or space (`.git.`, `.git `, `m.py.`), and
    8.3 short names of `.git` (`GIT~1`).
    """
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        raise ValueError("empty or invalid relative path")
    norm = rel_path.replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"absolute path not allowed: {rel_path!r}")
    if not p.parts or any(part in ("..", "") for part in p.parts):
        raise ValueError(f"path traversal not allowed: {rel_path!r}")
    for part in p.parts:
        if ":" in part:
            raise ValueError(f"':' (Windows alternate data stream / drive) not allowed in path: {rel_path!r}")
        if part != part.rstrip(" ."):
            raise ValueError(f"path segment with trailing dot or space not allowed: {rel_path!r}")
        if part.lower() == ".git" or _GIT_SHORTNAME_RE.match(part):
            raise ValueError(f".git modification not allowed: {rel_path!r}")
    return p


def _copy_repo_to_temp(repo_dir: Path, dst_dir: Path) -> None:
    """Copy a repository cleanly into `dst_dir`, excluding `.git`, build artifacts, and caches."""
    def _ignore(_src: str, names: list[str]) -> set[str]:
        return {n for n in names if n in _IGNORE_DIRS}

    shutil.copytree(repo_dir, dst_dir, ignore=_ignore, dirs_exist_ok=True, symlinks=False)


# Unified-diff header lines that describe operations an edits map (`{path: full text}`) cannot
# represent faithfully. `--apply` writes edits maps, so these are rejected fail-closed instead of being
# verified in one form and applied in another (e.g. a deletion that `--apply` would silently skip).
_UNSUPPORTED_DIFF_HEADERS: tuple[tuple[str, str], ...] = (
    ("deleted file mode", "file deletion"),
    ("rename from", "file rename"),
    ("rename to", "file rename"),
    ("copy from", "file copy"),
    ("copy to", "file copy"),
    ("old mode", "file mode change"),
    ("new mode", "file mode change"),
    ("similarity index", "file rename/copy"),
    ("dissimilarity index", "file rewrite/rename"),
    ("binary files", "binary file"),
    ("git binary patch", "binary file"),
)


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
# The only file mode an edits map can reproduce on `--apply`: a regular, non-executable file.
_REGULAR_FILE_MODE = "100644"


def unsupported_diff_reason(diff_text: str) -> str | None:
    """Return why `diff_text` cannot be applied faithfully as a text edits map, or None if supported.

    Rejected: deletions, renames, copies, mode changes, non-regular new files (`new file mode` other
    than `100644`, e.g. executable `100755` or symlink `120000`), binary patches and NUL bytes. New
    regular text files and in-place UTF-8 text modifications are supported.

    Headers are inspected ONLY outside hunk bodies: hunk line counts from each `@@ -a,b +c,d @@`
    header are tracked, so file CONTENT such as a context line ` old mode description` or
    `+Binary files are skipped.` is never mistaken for a git extended header.
    """
    if "\x00" in diff_text:
        return "unsupported patch: NUL byte (binary content)"
    old_rem = new_rem = 0
    for raw_line in diff_text.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if old_rem > 0 or new_rem > 0:
            if line.startswith("\\"):  # "\ No newline at end of file"
                continue
            tag = line[:1]
            if tag in (" ", ""):
                old_rem -= 1
                new_rem -= 1
                continue
            if tag == "-":
                old_rem -= 1
                continue
            if tag == "+":
                new_rem -= 1
                continue
            old_rem = new_rem = 0  # malformed / truncated hunk: fall through to header inspection
        m = _HUNK_HEADER_RE.match(line)
        if m:
            old_rem = int(m.group(1)) if m.group(1) is not None else 1
            new_rem = int(m.group(2)) if m.group(2) is not None else 1
            continue
        if line.startswith("\\"):
            continue
        low = line.lower()
        if low.startswith("new file mode"):
            mode = line[len("new file mode"):].strip()
            if mode != _REGULAR_FILE_MODE:
                return f"unsupported patch: non-regular new file mode {mode!r} (only {_REGULAR_FILE_MODE} is supported)"
            continue
        for prefix, what in _UNSUPPORTED_DIFF_HEADERS:
            if low.startswith(prefix):
                return f"unsupported patch: {what} ({line.strip()[:120]!r})"
        if line.startswith("+++ ") and line[4:].strip().split("\t", 1)[0] == "/dev/null":
            return "unsupported patch: file deletion ('+++ /dev/null')"
    return None


def _decode_text_strict(rel: str, raw: bytes) -> str:
    """Decode a touched file as strict UTF-8 text; binary / non-UTF-8 content raises ValueError."""
    if b"\x00" in raw:
        raise ValueError(f"unsupported patch: binary content (NUL byte) in {rel!r}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"unsupported patch: non-UTF-8 content in {rel!r} ({exc.reason})") from None


def _detect_eol(raw: bytes) -> str | None:
    """CRLF when the existing file mostly uses CRLF line endings, LF when it mostly uses LF, else None."""
    crlf = raw.count(b"\r\n")
    lf = raw.count(b"\n") - crlf
    if crlf == 0 and lf == 0:
        return None
    return "\r\n" if crlf > lf else "\n"


def preserve_line_endings(original: bytes | None, content: str) -> str:
    """Return `content` with the ORIGINAL file's line-ending convention.

    A candidate / CEGIS edit is usually LF text. Writing it over a CRLF file would silently convert
    the whole file to LF, so pure-LF content targeting a CRLF file is converted to CRLF. Content that
    already contains CR characters, new files, and LF files are returned unchanged (exact bytes).
    """
    if original is None or "\r" in content:
        return content
    if _detect_eol(original) == "\r\n":
        return content.replace("\n", "\r\n")
    return content


def _write_text_exact(target: Path, content: str) -> None:
    """Write `content` as exact UTF-8 bytes (no newline translation on any platform)."""
    target.write_bytes(content.encode("utf-8"))


def _diff_target_paths(diff_text: str) -> set[str]:
    """Repo-relative paths named by `--- a/X` / `+++ b/X` headers (unquoted paths only)."""
    paths: set[str] = set()
    for line in diff_text.splitlines():
        if not (line.startswith("--- ") or line.startswith("+++ ")):
            continue
        name = line[4:].split("\t", 1)[0].strip()
        if not name or name == "/dev/null" or name.startswith('"'):
            continue
        if name.startswith(("a/", "b/")):
            name = name[2:]
        paths.add(name)
    return paths


def _is_pure_crlf(raw: bytes) -> bool:
    """True when every line break is CRLF and there are no bare CR characters."""
    crlf = raw.count(b"\r\n")
    return crlf > 0 and raw.count(b"\n") == crlf and raw.count(b"\r") == crlf


def _apply_unified_diff_in_dir(work_dir: Path, diff_text: str) -> tuple[bool, str, dict[str, str]]:
    """Apply a unified diff inside an isolated temp checkout using `git apply`, returning touched files.

    Fail-closed (`ok=False` + reason) on deletions, renames/copies, mode changes, binary patches,
    NUL bytes and non-UTF-8 results: `--apply` can only write UTF-8 text files, so anything else would
    make the applied tree differ from the verified tree.

    Line endings: `git apply` runs with `core.autocrlf=false` so the result does not depend on the
    host's Git config. An LF patch (the usual LLM / `git diff` output) aimed at a pure-CRLF file (a
    typical Windows checkout) is handled by normalizing that file to LF for the apply and converting
    the patched result back to CRLF, so the file keeps its original convention.
    """
    if not diff_text.strip():
        return True, "", {}
    reason = unsupported_diff_reason(diff_text)
    if reason:
        return False, reason, {}
    before: dict[str, bytes] = {}
    for p in work_dir.rglob("*"):
        if p.is_file():
            before[p.relative_to(work_dir).as_posix()] = p.read_bytes()
    crlf_targets: dict[str, bytes] = {}
    if "\r\n" not in diff_text:
        for rel in _diff_target_paths(diff_text):
            raw = before.get(rel)
            if raw is not None and _is_pure_crlf(raw):
                crlf_targets[rel] = raw
                (work_dir / rel).write_bytes(raw.replace(b"\r\n", b"\n"))
    # Keep the patch file OUTSIDE the checkout so it can never collide with / leak into the tree.
    fd, patch_name = tempfile.mkstemp(prefix="apex_candidate_", suffix=".patch")
    patch_file = Path(patch_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(diff_text.encode("utf-8"))
        # `core.autocrlf=false`: Git for Windows ships `autocrlf=true` in its system config, which would
        # make `git apply` write CRLF into LF files and `--apply` would then silently convert them.
        proc = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "core.safecrlf=false",
             "apply", "--whitespace=nowarn", str(patch_file)],
            cwd=work_dir,
            env=build_test_env(work_dir),
            capture_output=True,
            text=True,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _restore_files(work_dir, crlf_targets)
        return False, str(exc), {}
    finally:
        patch_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        _restore_files(work_dir, crlf_targets)
        return False, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip(), {}

    for rel, original in crlf_targets.items():
        target = work_dir / rel
        if not target.is_file():
            continue  # deleted by the patch: reported as a deletion below
        patched = target.read_bytes()
        if patched == original.replace(b"\r\n", b"\n"):
            target.write_bytes(original)  # untouched by the patch: restore exact bytes
        elif b"\r" not in patched:
            target.write_bytes(patched.replace(b"\n", b"\r\n"))

    after: dict[str, bytes] = {}
    for p in work_dir.rglob("*"):
        if p.is_file():
            after[p.relative_to(work_dir).as_posix()] = p.read_bytes()
    deleted = sorted(set(before) - set(after))
    if deleted:
        return False, f"unsupported patch: file deletion ({', '.join(deleted[:5])})", {}

    touched: dict[str, str] = {}
    for rel, raw in after.items():
        if before.get(rel) != raw:
            try:
                validate_rel_path(rel)
                touched[rel] = _decode_text_strict(rel, raw)
            except ValueError as exc:
                return False, str(exc), {}
    return True, "", touched


def _restore_files(work_dir: Path, originals: dict[str, bytes]) -> None:
    for rel, raw in originals.items():
        try:
            (work_dir / rel).write_bytes(raw)
        except OSError:
            pass


def _materialize_candidate(repo_dir: Path, dst_dir: Path, cand: RepoCandidate) -> tuple[bool, str, dict[str, str]]:
    """Create an isolated checkout with `cand` applied and return `(ok, error, effective_edits)`.

    `effective_edits` hold the EXACT text written into the verified checkout (line endings of
    existing CRLF files preserved), so `apply_edits_to_repo` reproduces the verified tree byte-for-byte.
    """
    _copy_repo_to_temp(repo_dir, dst_dir)
    effective: dict[str, str] = {}
    if cand.unified_diff.strip():
        ok, err, touched = _apply_unified_diff_in_dir(dst_dir, cand.unified_diff)
        if not ok:
            return False, f"git apply failed: {err}", {}
        effective.update(touched)
    dst_resolved = dst_dir.resolve()
    repo_resolved = Path(repo_dir).resolve()
    for rel, content in cand.edits.items():
        p_rel = validate_rel_path(rel)
        target = (dst_resolved / Path(*p_rel.parts)).resolve()
        if not target.is_relative_to(dst_resolved):
            raise ValueError(f"path escape detected: {rel!r}")
        if "\x00" in content:
            return False, f"unsupported edit: NUL byte (binary content) in {rel!r}", {}
        original = target.read_bytes() if target.is_file() else None
        if original is not None and not _is_utf8_text(original):
            return False, (
                f"unsupported_patch_operation: binary or non-UTF-8 target file {rel!r} cannot be "
                "replaced by a full-file text edit"
            ), {}
        exact = preserve_line_endings(original, content)
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_text_exact(target, exact)
        key = p_rel.as_posix()
        # Zero-change edits are not changes: only keep files whose final bytes differ from the base repo.
        base_file = repo_resolved / Path(*p_rel.parts)
        base_raw = base_file.read_bytes() if base_file.is_file() else None
        if base_raw is not None and base_raw == exact.encode("utf-8"):
            effective.pop(key, None)
        else:
            effective[key] = exact
    return True, "", effective


def _is_utf8_text(raw: bytes) -> bool:
    """True when `raw` is NUL-free strict UTF-8 (a file an edits map can faithfully replace)."""
    if b"\x00" in raw:
        return False
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def file_sha256(path: Path) -> str | None:
    """sha256 hex digest of `path`'s bytes, or None when it is not an existing regular file."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def snapshot_base_hashes(repo_dir: Path, rel_paths: Sequence[str]) -> dict[str, str | None]:
    """`{rel: sha256 | None}` for `rel_paths` in `repo_dir` (input for `expected_base_hashes`)."""
    root = Path(repo_dir).resolve()
    out: dict[str, str | None] = {}
    for rel in rel_paths:
        p_rel = validate_rel_path(rel)
        out[p_rel.as_posix()] = file_sha256(root / Path(*p_rel.parts))
    return out


def _snapshot_repo_tree_hashes(repo_dir: Path) -> dict[str, str]:
    """Capture `{rel: sha256}` of every non-ignored regular file BEFORE verification copies `repo_dir`."""
    root = Path(repo_dir).resolve()
    out: dict[str, str] = {}
    for cur, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _IGNORE_DIRS]
        cur_p = Path(cur)
        for fn in filenames:
            fp = cur_p / fn
            if not fp.is_file():
                continue
            try:
                out[fp.relative_to(root).as_posix()] = hashlib.sha256(fp.read_bytes()).hexdigest()
            except OSError:
                continue
    return out


# Shell metacharacters that are rejected in `test_cmd`: commands run WITHOUT a shell, so these could
# only be an injection attempt (or, on Windows, be re-interpreted by cmd.exe for `.cmd`/`.bat` shims).
_SHELL_METACHARS: tuple[str, ...] = ("&&", "||", ";", "|", "&", "`", "$(", ">", "<", "\n", "\r", "\x00")
# Extra characters cmd.exe interprets inside arguments of a `.cmd` / `.bat` shim (e.g. `npm.cmd`).
_WINDOWS_BATCH_UNSAFE: tuple[str, ...] = ('"', "%", "^", "!")

# Environment variables inherited by the untrusted repository test command. Everything else
# (API keys, `FLOTRIS_APEX_TOKEN`, `STRATA_API_KEY`, `AWS_*`, `GH_TOKEN`, ...) is dropped.
TEST_ENV_ALLOWLIST: frozenset[str] = frozenset({
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
    "LANG", "LC_ALL", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "NODE_PATH", "APPDATA", "LOCALAPPDATA",
    # Non-secret OS / toolchain locations needed for Windows process start-up and Go / Rust caches.
    "SYSTEMDRIVE", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
    "GOPATH", "GOROOT", "GOCACHE", "GOMODCACHE", "CARGO_HOME", "RUSTUP_HOME",
})


def build_test_env(work_dir: Path, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Strict allowlisted environment for the repository's own `test_cmd` (no secrets inherited).

    `PYTEST_DISABLE_PLUGIN_AUTOLOAD` is deliberately NOT forced: the target repository's own pytest
    configuration (`addopts` using plugins) must keep working. Isolated generated tests still disable
    plugin autoload inside `_fast_worker`.
    """
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        if key.upper() in TEST_ENV_ALLOWLIST:
            env[key] = val
    env["PYTHONUTF8"] = "1"
    src_sub = work_dir / "src"
    pp_parts = [str(src_sub)] if src_sub.is_dir() else []
    pp_parts.append(str(work_dir))
    pp_key = next((k for k in env if k.upper() == "PYTHONPATH"), "PYTHONPATH")
    if env.get(pp_key):
        pp_parts.append(env.pop(pp_key))
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def _strip_windows_quotes(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
        return tok[1:-1]
    return tok


def parse_test_command(test_cmd: str | Sequence[str]) -> list[str]:
    """Split / validate `test_cmd` into an argv list that is executed WITHOUT a shell.

    A string command is split with `shlex` and rejected (`ValueError`) when it contains a shell
    metacharacter (`&&`, `||`, `;`, `|`, `&`, backticks, `$(`, `>`, `<`, newlines, NUL): command
    chaining / redirection is never supported. A list command is already an argv vector (each element
    is one literal argument, e.g. `["python", "-c", "import a; a.run()"]`), so only NUL bytes are
    rejected there; Windows batch shims get the stricter check in `resolve_test_argv`.
    """
    if isinstance(test_cmd, str):
        if any(m in test_cmd for m in _SHELL_METACHARS):
            raise ValueError(
                f"test_cmd contains a shell metacharacter (one of {' '.join(repr(m) for m in _SHELL_METACHARS)}); "
                "commands run without a shell, so chaining/redirection is not supported"
            )
        try:
            argv = shlex.split(test_cmd, posix=(os.name != "nt"))
        except ValueError as exc:
            raise ValueError(f"test_cmd could not be parsed: {exc}") from None
        if os.name == "nt":
            argv = [_strip_windows_quotes(a) for a in argv]
    elif isinstance(test_cmd, Sequence) and all(isinstance(a, str) for a in test_cmd):
        argv = list(test_cmd)
    else:
        raise ValueError("test_cmd must be a string or a sequence of strings")
    if not argv or not argv[0].strip():
        raise ValueError("test_cmd is empty")
    if any("\x00" in arg for arg in argv):
        raise ValueError("test_cmd argument contains a NUL byte")
    return argv


def resolve_test_argv(argv: Sequence[str], env: Mapping[str, str]) -> list[str]:
    """Resolve `argv[0]` through the (allowlisted) PATH so `npm` -> `npm.cmd` works with `shell=False`
    on Windows. Arguments to `.cmd` / `.bat` shims (re-parsed by cmd.exe) are additionally restricted."""
    out = list(argv)
    path_val = next((v for k, v in env.items() if k.upper() == "PATH"), None)
    resolved = shutil.which(out[0], path=path_val)
    if resolved:
        out[0] = resolved
    # `rstrip(" .")`: Windows ignores trailing dots / spaces, so `run.bat ` is still a batch shim.
    if os.name == "nt" and out[0].rstrip(" .").lower().endswith((".cmd", ".bat")):
        for arg in out[1:]:
            if any(ch in arg for ch in (*_SHELL_METACHARS, *_WINDOWS_BATCH_UNSAFE)):
                raise ValueError(f"test_cmd argument {arg!r} is unsafe for a Windows batch shim ({out[0]})")
    return out


def run_repo_test_command(
    work_dir: Path,
    test_cmd: str | Sequence[str],
    *,
    timeout_s: float = 60.0,
    extra_env: Mapping[str, str] | None = None,
) -> CommandResult:
    """Execute the repository's real test command inside `work_dir`.

    Security: the command is NEVER run through a shell (`shell=False`; string commands are split with
    `shlex` and shell metacharacters raise `ValueError`), and it receives only an allowlisted
    environment (`build_test_env`), so secrets such as `STRATA_API_KEY` / `FLOTRIS_APEX_TOKEN` are not
    inherited by untrusted repository code.
    """
    t0 = time.monotonic()
    env = build_test_env(work_dir, extra_env)
    argv = resolve_test_argv(parse_test_command(test_cmd), env)
    try:
        proc = subprocess.run(
            argv,
            cwd=work_dir,
            env=env,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-4000:]
        return CommandResult(proc.returncode == 0, proc.returncode, out, round(time.monotonic() - t0, 3))
    except subprocess.TimeoutExpired:
        return CommandResult(False, 124, f"TimeoutExpired ({timeout_s}s)", round(time.monotonic() - t0, 3))
    except OSError as exc:
        return CommandResult(False, 127, f"OSError: {exc}", round(time.monotonic() - t0, 3))


def run_isolated_repo_pytest(
    repo_dir: Path,
    edits: Mapping[str, str],
    test_name: str,
    test_source: str,
    *,
    timeout_s: float = 6.0,
) -> TestOutcome:
    """Run one generated pytest function against `repo_dir + edits` in a clean temp directory."""
    with tempfile.TemporaryDirectory(prefix="repo_apex_t_") as td:
        work = Path(td).resolve()
        _copy_repo_to_temp(repo_dir, work)
        for rel, content in edits.items():
            p_rel = validate_rel_path(rel)
            dest = (work / Path(*p_rel.parts)).resolve()
            if not dest.is_relative_to(work):
                raise ValueError(f"path escape detected: {rel!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            _write_text_exact(dest, content)
        tfile = work / "tests" / "_apex_generated_spec.py"
        tfile.parent.mkdir(parents=True, exist_ok=True)
        tfile.write_text(test_source, encoding="utf-8", newline="\n")
        extra_path = [str(work / "src")] if (work / "src").is_dir() else []
        extra_path.append(str(work))
        res = run_in_worker(
            {
                "kind": "pytest_unit",
                "cwd": str(work),
                "extra_path": extra_path,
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


def collect_repo_context(
    repo_dir: Path,
    issue: str,
    touched_paths: Sequence[str],
    *,
    context_files: Sequence[str] = (),
    max_chars: int = 16_000,
    adapter: LanguageAdapter | None = None,
) -> dict[str, Any]:
    """Collect pre-edit base source, docs, and existing tests strictly without leaking candidate diffs.

    Only files of the LIVE (unmodified) repository are read; candidate edits are never included. With a
    non-Python `adapter`, its manifest (`package.json` / `go.mod` / `Cargo.toml`), test files and harness
    hints (module format, generated test path, exported names) are added; Python rendering is unchanged.
    """
    repo_dir = Path(repo_dir)
    root = repo_dir.resolve()
    chosen: list[str] = []
    seen: set[str] = set()

    def _add(rel: str) -> None:
        try:
            p_rel = validate_rel_path(rel)
        except ValueError:
            return
        norm = p_rel.as_posix()
        if norm in seen:
            return
        p = (root / Path(*p_rel.parts)).resolve()
        if p.is_relative_to(root) and p.is_file() and p.stat().st_size <= 100_000:
            seen.add(norm)
            chosen.append(norm)

    for cf in context_files:
        _add(cf)
    for doc in ("docs/spec.md", "docs/contract.md", "README.md"):
        _add(doc)
    if adapter is not None:
        for manifest in adapter.context_files(repo_dir):
            _add(manifest)
    for tp in touched_paths:
        _add(tp)
    # Include up to 2 existing test files for import/API conventions
    for rel in (adapter or PythonPytestAdapter()).collect_test_files(repo_dir, max_files=2):
        _add(rel)

    blocks: list[str] = []
    used = 0
    file_map: dict[str, str] = {}
    for rel in chosen:
        txt = (repo_dir / rel).read_text(encoding="utf-8", errors="replace")
        chunk = f"### {rel}\n```\n{txt}\n```\n"
        if used + len(chunk) > max_chars and blocks:
            continue
        file_map[rel] = txt
        blocks.append(chunk)
        used += len(chunk)
    hints = adapter.context_hints(repo_dir, touched_paths) if adapter is not None else ""
    return {
        "issue": issue,
        "files": file_map,
        "language": adapter.language if adapter is not None else "python",
        "rendered": (
            f"## Issue / Specification\n{issue}\n\n"
            + (f"{hints}\n" if hints else "")
            + "## Base Repository Context (pre-edit)\n"
            + "\n".join(blocks)
        ),
    }


def is_python_pytest_repo(repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
    cmd_str = test_cmd if isinstance(test_cmd, str) else " ".join(test_cmd)
    if "pytest" in cmd_str.lower():
        return True
    if any(p.endswith(".py") for p in touched_paths):
        return any(repo_dir.glob("tests/test_*.py")) or any(repo_dir.glob("test_*.py"))
    return False


def resolve_backend_caps(
    model: str,
    *,
    backend_family: str | None = None,
    backend_caps: BackendCapabilities | None = None,
) -> BackendCapabilities:
    """Explicit caps > explicit family (`auto`/None = infer from model id) > inference."""
    if backend_caps is not None:
        return backend_caps
    fam = (backend_family or "auto").strip().lower()
    return infer_backend_capabilities(model, explicit=None if fam == "auto" else {"model_family": fam})


def build_repo_chat_body(
    *,
    model: str,
    caps: BackendCapabilities,
    messages: Sequence[Mapping[str, str]],
    temperature: float,
    seed: int,
    max_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    """Chat body for repo-APEX calls: `loop_passes` only on looped backends (Qwen 3.8: T=2)."""
    body: dict[str, Any] = {
        "model": model,
        "temperature": float(temperature),
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": int(max_tokens),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        "messages": [dict(m) for m in messages],
    }
    if caps.supports_loop_passes and caps.default_verify_passes is not None:
        body["loop_passes"] = int(caps.default_verify_passes)
    sanitized, _ = sanitize_chat_payload(body, caps)
    return sanitized


def generate_repo_spec_tests_via_http(
    repo_context: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    metamorphic: bool = False,
    seed: int = 42,
    temperature: float = 0.0,
    caps: BackendCapabilities | None = None,
    adapter: LanguageAdapter | None = None,
    usage: dict[str, int] | None = None,
) -> str:
    """Spec (or metamorphic/property) test synthesis from the zero-leakage repo context.

    The explicit `caps` are forwarded to `_post_chat_completion`, so an explicit backend override is
    never re-inferred from `body["model"]` on the wire (Phase-A audit P1-4)."""
    ad = adapter or PythonPytestAdapter()
    pr = ad.prompts()
    sys_prompt = pr.metamorphic if metamorphic else pr.spec
    caps = caps or infer_backend_capabilities(model)
    body = build_repo_chat_body(
        model=model,
        caps=caps,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": str(repo_context["rendered"])},
        ],
        temperature=temperature,
        seed=seed,
        max_tokens=3584 if metamorphic else 3072,
        enable_thinking=False,
    )
    raw = _post_chat_completion(base_url=base_url, api_key=api_key, body=body, caps=caps, usage_sink=usage)
    return ad.extract_test_code(raw)


def generate_repo_diff_tests_via_http(
    repo_dir: Path,
    issue: str,
    edits_1: Mapping[str, str],
    edits_2: Mapping[str, str],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 77,
    caps: BackendCapabilities | None = None,
    adapter: LanguageAdapter | None = None,
    usage: dict[str, int] | None = None,
    context_hints: str = "",
) -> str:
    ad = adapter or PythonPytestAdapter()
    caps = caps or infer_backend_capabilities(model)
    base_map = {
        path: (repo_dir / path).read_text(encoding="utf-8", errors="replace")
        for path in sorted(set(edits_1) | set(edits_2))
        if (repo_dir / path).is_file()
    }
    diff_txt = build_candidate_unified_diff(base_map, edits_1, edits_2, max_chars=6000)
    if not diff_txt:
        return ""
    user_msg = (
        f"## Issue / Specification\n{issue}\n\n"
        + (f"{context_hints}\n" if context_hints else "")
        + f"## Unified Diff Between Anonymous Candidates\n```diff\n{diff_txt}\n```\n"
    )
    body = build_repo_chat_body(
        model=model,
        caps=caps,
        messages=[
            {"role": "system", "content": ad.prompts().differential},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        seed=seed,
        max_tokens=3072,
        enable_thinking=False,
    )
    raw = _post_chat_completion(base_url=base_url, api_key=api_key, body=body, caps=caps, usage_sink=usage)
    return ad.extract_test_code(raw)


def cegis_repair_repo_via_http(
    repo_dir: Path,
    issue: str,
    current_edits: Mapping[str, str],
    failing_outcomes: Sequence[TestOutcome],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    seed: int = 42,
    max_failures_shown: int = 4,
    caps: BackendCapabilities | None = None,
    adapter: LanguageAdapter | None = None,
    usage: dict[str, int] | None = None,
    cegis_max_tokens: int = DEFAULT_CEGIS_MAX_TOKENS,
) -> dict[str, str] | None:
    """One-shot CEGIS repair. `cegis_max_tokens` (default 12288) leaves thinking-enabled backends
    (e.g. `Qwen4-35B-A3B`) room to close `<think>` AND emit the complete repaired file(s)."""
    if not failing_outcomes or not current_edits:
        return None
    ad = adapter or PythonPytestAdapter()
    caps = caps or infer_backend_capabilities(model)
    fence = ad.code_fence
    src_block = "\n\n".join(f"### {p}\n```{fence}\n{c}\n```" for p, c in sorted(current_edits.items()))
    fail_blocks = [
        f"#### Failing Test: `{o.name}`\n```{fence}\n{o.test_source.strip()}\n```\n"
        f"Traceback:\n```\n{o.traceback_excerpt.strip()}\n```"
        for o in list(failing_outcomes)[:max_failures_shown]
    ]
    user_msg = (
        f"## Issue / Specification\n{issue}\n\n"
        f"## Current Modified Files\n{src_block}\n\n"
        f"## Failing Independent Spec/Property Tests\n" + "\n\n".join(fail_blocks) + "\n"
    )
    body = build_repo_chat_body(
        model=model,
        caps=caps,
        messages=[
            {"role": "system", "content": ad.prompts().cegis},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        seed=seed,
        max_tokens=int(cegis_max_tokens),
        enable_thinking=True,
    )
    raw = _post_chat_completion(base_url=base_url, api_key=api_key, body=body, timeout_s=240.0, caps=caps,
                                usage_sink=usage)
    repaired = ad.parse_repair_response(raw, set(current_edits.keys()))
    if not repaired:
        return None
    return {**current_edits, **repaired}


_UNANIMOUS_BROKEN_TEST_MARKERS: tuple[str, ...] = (
    "ImportError",
    "ModuleNotFoundError",
    "SyntaxError",
    "IndentationError",
    "TabError",
    "NameError",
    "AttributeError",
    "TypeError",
    "TimeoutExpired",
    "OSError",
    "PermissionError",
    "FileNotFoundError",
    "ERROR collecting",
)

_UNANIMOUS_SPEC_ASSERT_MARKERS: tuple[str, ...] = (
    "AssertionError",
    "DID NOT RAISE",
    "Failed:",
    "E       assert ",
    "E   assert ",
)


def is_clean_spec_assertion_failure(outcome: TestOutcome) -> bool:
    """Return True only when a failing test failed via a clean spec assertion/raises check,
    excluding broken imports, syntax errors, missing attributes, wrong signatures, or timeouts."""
    if outcome.passed:
        return False
    tb = outcome.traceback_excerpt or ""
    if not tb.strip():
        return False
    if any(marker in tb for marker in _UNANIMOUS_BROKEN_TEST_MARKERS):
        return False
    return any(marker in tb for marker in _UNANIMOUS_SPEC_ASSERT_MARKERS)


def resolve_language_adapter(
    repo_dir: Path,
    test_cmd: str | Sequence[str],
    touched_paths: Sequence[str],
    *,
    language: str | None = None,
    language_adapter: LanguageAdapter | None = None,
    generated_test_source: str | None = None,
) -> LanguageAdapter | None:
    """Explicit adapter > explicit `language` (`auto`/None = detect) > detection. A caller-provided
    `generated_test_source` keeps the legacy behaviour of forcing pytest when nothing is detected."""
    if language_adapter is not None:
        return language_adapter
    lang = (language or "auto").strip().lower()
    if lang not in ("", "auto"):
        return get_language_adapter(lang)
    adapter = select_language_adapter(repo_dir, test_cmd, touched_paths)
    if adapter is None and generated_test_source:
        adapter = PythonPytestAdapter()
    return adapter


def verify_repo_candidates(
    repo_dir: Path | str,
    issue: str,
    candidates: Sequence[RepoCandidate],
    *,
    test_cmd: str | Sequence[str] = "pytest -q",
    context_files: Sequence[str] = (),
    base_url: str = "http://127.0.0.1:18081",
    model: str = "qwen3.8-flash-next-iq3_s-dual",
    api_key: str = "",
    generated_test_source: str | None = None,
    enable_differential: bool = True,
    enable_cegis: bool = True,
    enable_unanimous_cegis: bool = True,
    max_workers: int = 4,
    test_timeout_s: float = 60.0,
    spec_gen_fn: Callable[[Mapping[str, Any]], str] | None = None,
    meta_gen_fn: Callable[[Mapping[str, Any]], str] | None = None,
    diff_gen_fn: Callable[[Mapping[str, str], Mapping[str, str]], str] | None = None,
    cegis_fn: Callable[[Mapping[str, str], Sequence[TestOutcome]], dict[str, str] | None] | None = None,
    py_test_runner: Callable[[Path, Mapping[str, str], str, str], TestOutcome] | None = None,
    enable_anti_hardcoding: bool = True,
    backend_family: str | None = None,
    backend_caps: BackendCapabilities | None = None,
    language: str | None = None,
    language_adapter: LanguageAdapter | None = None,
    test_runner: Callable[[Path, Mapping[str, str], str, str], TestOutcome] | None = None,
    unit_test_timeout_s: float | None = None,
    cegis_max_tokens: int = DEFAULT_CEGIS_MAX_TOKENS,
) -> RepoApexResult:
    """Verify and select (or Pareto-repair) the best candidate patch for any real Git repository.

    A `LanguageAdapter` (Python pytest, JavaScript `node --test`, Go `go test`, Rust `cargo test`) is
    selected from `language` / `test_cmd` / touched files. When one matches AND its toolchain is
    available, the complete APEX pipeline runs (public dominance, zero-leakage Spec + Metamorphic
    synthesis, isolated execution + CodeT filter, differential tie-break, unanimous-failure rescue,
    Strict Pareto + anti-hardcoding CEGIS). Otherwise strict public-pass dominance picks the earliest
    public-OK candidate (`generic_test_cmd_passed_*`) and `adapter_status` records why.
    """
    t0 = time.monotonic()
    caps = resolve_backend_caps(model, backend_family=backend_family, backend_caps=backend_caps)
    root = Path(repo_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"repo_dir does not exist: {root}")
    if not candidates:
        raise ValueError("candidates must be non-empty")
    names = [c.name for c in candidates]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate candidate names: {dupes}")
    parse_test_command(test_cmd)  # fail fast (ValueError) on shell metacharacters / empty command
    usage = new_token_usage()

    # 1. Snapshot repo file hashes BEFORE copying, then materialize & execute real `test_cmd`
    initial_tree_hashes = _snapshot_repo_tree_hashes(root)
    effective_edits: list[dict[str, str]] = []
    public_results: dict[str, dict[str, Any]] = {}
    eligible: list[tuple[int, RepoCandidate, dict[str, str]]] = []
    all_touched: list[str] = []
    base_hashes: dict[str, str | None] = {}

    for i, cand in enumerate(candidates):
        with tempfile.TemporaryDirectory(prefix="repo_apex_pub_") as td:
            work = Path(td)
            ok_apply, err_apply, eff = _materialize_candidate(root, work, cand)
            effective_edits.append(eff)
            all_touched.extend(eff.keys())
            for rel in eff:
                if rel not in base_hashes:
                    base_hashes[rel] = initial_tree_hashes.get(rel)
            if not ok_apply:
                public_results[cand.name] = {"ok": False, "exit_code": -1, "error": err_apply}
                continue
            cmd_res = run_repo_test_command(work, test_cmd, timeout_s=test_timeout_s)
            public_results[cand.name] = {
                "ok": cmd_res.ok,
                "exit_code": cmd_res.exit_code,
                "elapsed_s": cmd_res.elapsed_s,
                "output_tail": cmd_res.output[-600:],
            }
            if cmd_res.ok and eff:
                eligible.append((i, cand, eff))

    touched_unique = list(dict.fromkeys(all_touched))
    adapter = resolve_language_adapter(
        root, test_cmd, touched_unique, language=language, language_adapter=language_adapter,
        generated_test_source=generated_test_source,
    )
    lang = adapter.language if adapter is not None else "generic"
    adapter_ok = adapter is not None and adapter.available()
    if adapter is None:
        adapter_status = "no_language_adapter"
    elif not adapter_ok:
        adapter_status = f"unavailable: {adapter.unavailable_reason() or 'toolchain not found'}"
    else:
        adapter_status = "ok"

    if not eligible:
        return RepoApexResult(
            chosen_name=candidates[0].name,
            chosen_index=0,
            chosen_edits=effective_edits[0],
            chosen_public_ok=False,
            reason="no_public_ok_candidate",
            total_generated_tests=0,
            valid_tests=0,
            scores_by_name={},
            public_results=public_results,
            differential={"triggered": False, "valid": 0, "scores": {}},
            cegis={"attempted": False, "accepted": False, "reason": "skipped"},
            wall_s=round(time.monotonic() - t0, 2),
            language=lang,
            token_usage=usage,
            adapter_status=adapter_status,
            base_hashes=dict(base_hashes),
        )

    # Deduplicate identical effective edits preserving earliest anchor index
    unique_elig: list[tuple[int, RepoCandidate, dict[str, str]]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()
    for item in eligible:
        sig = tuple(sorted(item[2].items()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_elig.append(item)

    diff_meta: dict[str, Any] = {"triggered": False, "valid": 0, "scores": {}}
    cegis_meta: dict[str, Any] = {"attempted": False, "accepted": False, "reason": "skipped"}

    if not adapter_ok:
        # No adapter matched, or the language toolchain is missing on this host: pick the earliest
        # public_ok candidate (strict public-pass dominance). Never fake-pass generated tests.
        i0, c0, e0 = unique_elig[0]
        return RepoApexResult(
            chosen_name=c0.name,
            chosen_index=i0,
            chosen_edits=e0,
            chosen_public_ok=True,
            reason=f"generic_test_cmd_passed_{c0.name}",
            total_generated_tests=0,
            valid_tests=0,
            scores_by_name={c.name: 1 for _, c, _ in unique_elig},
            public_results=public_results,
            differential=diff_meta,
            cegis=cegis_meta,
            wall_s=round(time.monotonic() - t0, 2),
            language=lang,
            token_usage=usage,
            adapter_status=adapter_status,
            base_hashes=dict(base_hashes),
        )
    assert adapter is not None

    # 2. Synthesize or parse independent Spec + Metamorphic tests (zero confirmation bias!)
    repo_ctx = collect_repo_context(root, issue, touched_unique, context_files=context_files, adapter=adapter)
    if generated_test_source is not None:
        tests = adapter.combine_split_suites([("spec", generated_test_source)])
    else:
        s_fn = spec_gen_fn or (
            lambda ctx: generate_repo_spec_tests_via_http(
                ctx, base_url=base_url, model=model, api_key=api_key, metamorphic=False, seed=42, temperature=0.0,
                caps=caps, adapter=adapter, usage=usage,
            )
        )
        m_fn = meta_gen_fn or (
            lambda ctx: generate_repo_spec_tests_via_http(
                ctx, base_url=base_url, model=model, api_key=api_key, metamorphic=True, seed=101, temperature=0.35,
                caps=caps, adapter=adapter, usage=usage,
            )
        )
        tests = adapter.combine_split_suites([("spec", s_fn(repo_ctx)), ("meta", m_fn(repo_ctx))])

    custom_runner = test_runner or py_test_runner
    unit_kw: dict[str, Any] = {} if unit_test_timeout_s is None else {"timeout_s": float(unit_test_timeout_s)}
    runner = custom_runner or (
        lambda rdir, ed, nm, src: adapter.run_single_test(rdir, ed, nm, src, **unit_kw)
    )

    def _run_suite_on_edits(edits: Mapping[str, str], tlist: Sequence[tuple[str, str]]) -> list[TestOutcome]:
        if not tlist:
            return []
        if max_workers <= 1 or len(tlist) <= 1 or custom_runner is not None:
            return [runner(root, edits, nm, src) for nm, src in tlist]
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tlist))) as ex:
            futs = [ex.submit(runner, root, edits, nm, src) for nm, src in tlist]
            return [f.result() for f in futs]

    outcomes_by_name: dict[str, list[TestOutcome]] = {}
    pass_sets: dict[str, set[str]] = {}
    for _, c, eff in unique_elig:
        outs = _run_suite_on_edits(eff, tests)
        outcomes_by_name[c.name] = outs
        pass_sets[c.name] = {o.name for o in outs if o.passed}

    unanimous_names: set[str] = set()
    diff_test_names: set[str] = set()
    cegis_mode = "disagreement_repair"
    if len(unique_elig) == 1:
        best_i, best_c, best_edits = unique_elig[0]
        valid_names = set(pass_sets[best_c.name])
        scores = {best_c.name: len(valid_names)}
        reason = f"only_{best_c.name}_public_ok"
        failing_for_cegis = [o for o in outcomes_by_name[best_c.name] if not o.passed]
        cegis_eval_tests = tests
        cegis_base_pass = pass_sets[best_c.name]
        cegis_mode = "single_candidate"
    else:
        valid_names = {nm for nm, _ in tests if any(nm in pass_sets[c.name] for _, c, _ in unique_elig)}
        scores = {c.name: len(pass_sets[c.name] & valid_names) for _, c, _ in unique_elig}

        top_sc = max(scores.values()) if scores else 0
        tied = [(i, c, eff) for i, c, eff in unique_elig if scores[c.name] == top_sc]
        if len(tied) >= 2 and enable_differential:
            diff_meta["triggered"] = True
            d_fn = diff_gen_fn or (
                lambda a, b: generate_repo_diff_tests_via_http(
                    root, issue, a, b, base_url=base_url, model=model, api_key=api_key, caps=caps,
                    adapter=adapter, usage=usage, context_hints=adapter.context_hints(root, touched_unique),
                )
            )
            # Differential tests are generated from at most 2 pairs (tied[0] vs tied[1] and, for a 3+-way
            # tie, tied[0] vs tied[2]) to bound LLM cost, merged + de-duplicated, and then EVERY tied
            # candidate is evaluated on the exact same combined suite (no candidate is excluded).
            pairs = [(tied[0], tied[1])] + ([(tied[0], tied[2])] if len(tied) >= 3 else [])
            diff_meta["pairs"] = [[a[1].name, b[1].name] for a, b in pairs]
            existing_names = {nm for nm, _ in tests}
            seen_src: set[str] = set()
            diff_tests = []
            for (_, _, ea), (_, _, eb) in pairs:
                for nm, src in adapter.split_tests(d_fn(ea, eb)):
                    key = src.strip()
                    if key in seen_src:  # identical test produced by both pairs: keep one copy
                        continue
                    seen_src.add(key)
                    while nm in existing_names:  # never let a tie-breaker id shadow a spec/meta test id
                        nm = f"{nm}_dup"
                    existing_names.add(nm)
                    diff_tests.append((nm, src))
            if diff_tests:
                d_outs_by: dict[str, list[TestOutcome]] = {}
                d_pass_by: dict[str, set[str]] = {}
                for _, c_t, e_t in tied:
                    outs_t = _run_suite_on_edits(e_t, diff_tests)
                    d_outs_by[c_t.name] = outs_t
                    d_pass_by[c_t.name] = {o.name for o in outs_t if o.passed}
                d_valid: set[str] = set().union(*d_pass_by.values())
                diff_meta["valid"] = len(d_valid)
                diff_meta["scores"] = {nm: len(ps & d_valid) for nm, ps in d_pass_by.items()}
                for nm, ps in d_pass_by.items():
                    scores[nm] += len(ps & d_valid)
                tests = list(tests) + diff_tests
                diff_test_names = {nm for nm, _ in diff_tests}
                # Differential tie-breakers join the CodeT-valid set (after scoring, so no double count):
                # the CEGIS base pass set / eval suite then include them and a repair that regresses a
                # passing differential test is rejected by the Strict Pareto Gate.
                valid_names |= d_valid
                for nm in d_pass_by:
                    pass_sets[nm] = pass_sets[nm] | d_pass_by[nm]
                    outcomes_by_name[nm] = list(outcomes_by_name[nm]) + list(d_outs_by[nm])

        best_i, best_c, best_edits = max(unique_elig, key=lambda x: scores[x[1].name])
        anchor_name = unique_elig[0][1].name
        reason = (
            f"{best_c.name}_strictly_higher_repo_apex_score"
            if best_c.name != anchor_name
            else f"{anchor_name}_retained_anchor"
        )
        failing_for_cegis = [
            o for o in outcomes_by_name[best_c.name] if (o.name in valid_names) and (not o.passed)
        ]
        cegis_eval_tests = [(nm, src) for nm, src in tests if nm in valid_names]
        cegis_base_pass = pass_sets[best_c.name] & valid_names

        # Unanimous-Failure Pareto Rescue: when every candidate fails the same clean spec
        # assertion(s) (e.g., all patches missed a documented edge-case error contract),
        # hand ONLY clean assertion/raises failures (never import / syntax / reference / type errors,
        # as judged by the language adapter) to CEGIS while keeping the Strict Pareto Gate
        # (public_ok + 0 regressions + strict gain).
        if enable_unanimous_cegis and not failing_for_cegis:
            unanimous_fails = [
                o
                for o in outcomes_by_name[best_c.name]
                if (o.name not in valid_names) and (o.name not in diff_test_names)
                and adapter.is_clean_spec_assertion_failure(o)
            ]
            if unanimous_fails:
                unanimous_names = {o.name for o in unanimous_fails}
                failing_for_cegis = unanimous_fails
                cegis_eval_tests = [(nm, src) for nm, src in tests if (nm in valid_names) or (nm in unanimous_names)]
                cegis_mode = "unanimous_rescue"

    chosen_name = best_c.name
    chosen_edits = dict(best_edits)

    # 3. Closed-Loop Pareto-Gated CEGIS Surgical Repair
    if enable_cegis and failing_for_cegis:
        cegis_meta["attempted"] = True
        cegis_meta["mode"] = cegis_mode
        if unanimous_names:
            cegis_meta["unanimous_candidates"] = len(unanimous_names)
        r_fn = cegis_fn or (
            lambda cur, fails: cegis_repair_repo_via_http(
                root, issue, cur, fails, base_url=base_url, model=model, api_key=api_key, caps=caps,
                adapter=adapter, usage=usage, cegis_max_tokens=cegis_max_tokens,
            )
        )
        repaired = r_fn(chosen_edits, failing_for_cegis)
        if repaired and repaired != chosen_edits:
            with tempfile.TemporaryDirectory(prefix="repo_apex_cegis_") as td:
                work = Path(td)
                ok_ap, _, rep_eff = _materialize_candidate(root, work, RepoCandidate("cegis", edits=repaired))
                pub_ok = ok_ap and run_repo_test_command(work, test_cmd, timeout_s=test_timeout_s).ok
            rep_outs = _run_suite_on_edits(rep_eff, cegis_eval_tests) if pub_ok else []
            rep_pass = {o.name for o in rep_outs if o.passed}
            verdict = None
            if enable_anti_hardcoding and ok_ap:
                # Pre-repair content of every repaired file: the candidate's edit, else the base repo file.
                before_map: dict[str, str] = {}
                for rel in rep_eff:
                    if rel in chosen_edits:
                        before_map[rel] = chosen_edits[rel]
                    else:
                        base_p = root / rel
                        if base_p.is_file():
                            before_map[rel] = base_p.read_bytes().decode("utf-8", errors="replace")
                verdict = check_cegis_hardcoding_overfit(before_map, rep_eff, failing_for_cegis, language=adapter.language)
                cegis_meta["anti_hardcoding"] = verdict.to_dict()
            acc, acc_reason = evaluate_pareto_cegis_acceptance(
                cegis_base_pass, rep_pass, repaired_public_ok=pub_ok, anti_hardcoding=verdict
            )
            cegis_meta.update({
                "accepted": acc,
                "reason": acc_reason,
                "base_passed": len(cegis_base_pass),
                "repaired_passed": len(rep_pass),
                "repaired_public_ok": pub_ok,
            })
            if acc:
                if unanimous_names:
                    valid_names |= (rep_pass & unanimous_names)
                chosen_name = f"{chosen_name}_cegis"
                chosen_edits = rep_eff
                scores[chosen_name] = len(rep_pass)
                reason = f"{chosen_name}_pareto_repaired"
        else:
            cegis_meta["reason"] = "no_bug_or_no_change"

    return RepoApexResult(
        chosen_name=chosen_name,
        chosen_index=best_i,
        chosen_edits=chosen_edits,
        chosen_public_ok=True,
        reason=reason,
        total_generated_tests=len(tests),
        valid_tests=len(valid_names),  # already includes the valid differential tie-breaker tests
        scores_by_name=scores,
        public_results=public_results,
        differential=diff_meta,
        cegis=cegis_meta,
        wall_s=round(time.monotonic() - t0, 2),
        language=lang,
        token_usage=usage,
        adapter_status=adapter_status,
        base_hashes={**{r: initial_tree_hashes.get(r) for r in chosen_edits if r not in base_hashes}, **base_hashes},
    )


def apply_edits_to_repo(
    repo_dir: Path,
    edits: Mapping[str, str],
    *,
    expected_base_hashes: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Write validated candidate edits into `repo_dir` ONLY when caller explicitly requests apply.

    `edits` must be the `chosen_edits` of a verification run: they already hold the exact text that
    was verified (line endings preserved), and they are written byte-for-byte (UTF-8, no newline
    translation). Every path is validated before anything is written, and each write is read back.

    Fail-closed before ANY write:
    - an existing binary (NUL byte) or non-UTF-8 target raises `ValueError` (a text edit cannot
      faithfully replace it);
    - with `expected_base_hashes` (`RepoApexResult.base_hashes`), every target must still have the
      sha256 (or absence, `None`) recorded at verification time, else `RuntimeError` (the file changed
      concurrently; writing would overwrite the user's edit / apply on an unverified base). A target
      missing from the mapping is also refused.
    """
    root = Path(repo_dir).resolve()
    plan: list[tuple[str, Path, bytes]] = []
    for rel, content in edits.items():
        p_rel = validate_rel_path(rel)
        dest = (root / Path(*p_rel.parts)).resolve()
        if not dest.is_relative_to(root):
            raise ValueError(f"path escape detected: {rel!r}")
        if not isinstance(content, str) or "\x00" in content:
            raise ValueError(f"refusing to apply non-text content to {rel!r}")
        if dest.is_file() and not _is_utf8_text(dest.read_bytes()):
            raise ValueError(
                f"unsupported_patch_operation: refusing to overwrite binary or non-UTF-8 file {rel!r}"
            )
        plan.append((p_rel.as_posix(), dest, content.encode("utf-8")))
    expected: dict[str, str | None] | None = None
    if expected_base_hashes is not None:
        expected = {validate_rel_path(k).as_posix(): v for k, v in expected_base_hashes.items()}
        changed: list[str] = []
        for rel, dest, _ in plan:
            if rel not in expected or file_sha256(dest) != expected[rel]:
                changed.append(rel)
        if changed:
            raise RuntimeError(
                "refusing to apply: target file(s) changed since verification (or have no verified base "
                f"hash): {', '.join(changed[:10])}"
            )
    written: list[str] = []
    for rel, dest, data in plan:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if expected is not None:
            exp_hash = expected[rel]
            if exp_hash is None:
                try:
                    fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                except FileExistsError:
                    raise RuntimeError(
                        f"refusing to apply: target file(s) changed since verification: {rel}"
                    ) from None
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
            else:
                if file_sha256(dest) != exp_hash:
                    raise RuntimeError(
                        f"refusing to apply: target file(s) changed since verification: {rel}"
                    )
                fd, tmp_name = tempfile.mkstemp(prefix=".flotris_apply_", dir=str(dest.parent))
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data)
                    if os.name != "nt":
                        try:
                            os.chmod(tmp_path, dest.stat().st_mode)
                        except OSError:
                            pass
                    if file_sha256(dest) != exp_hash:
                        raise RuntimeError(
                            f"refusing to apply: target file(s) changed since verification: {rel}"
                        )
                    os.replace(tmp_path, dest)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
        else:
            dest.write_bytes(data)
        if dest.read_bytes() != data:
            raise OSError(f"post-apply verification failed for {rel!r}")
        written.append(rel)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generic Git Repository APEX Candidate Verification & CEGIS CLI")
    ap.add_argument("--repo", type=Path, required=True, help="Path to target Git repository")
    ap.add_argument("--issue", default="", help="Issue description / PR spec text")
    ap.add_argument("--issue-file", type=Path, default=None, help="File containing issue/spec text")
    ap.add_argument("--test-cmd", default="pytest -q", help="Repository test command (e.g. 'pytest -q', 'npm test')")
    ap.add_argument("--candidate", action="append", default=[], help="Candidate spec 'name=path/to/patch.diff' (repeatable)")
    ap.add_argument("--candidates-json", type=Path, default=None, help="JSON list of {name, edits?, unified_diff?}")
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--backend-family", default="auto", choices=("auto", *KNOWN_FAMILIES),
                    help="Backend capability family (default: infer from --model)")
    ap.add_argument("--no-anti-hardcoding", action="store_true", help="Disable the CEGIS anti-hardcoding gate")
    ap.add_argument("--language", default="auto", choices=("auto", *ADAPTER_CLASSES),
                    help="Language adapter (default: detect from --test-cmd / touched files)")
    ap.add_argument("--no-cegis", action="store_true")
    ap.add_argument("--no-unanimous-cegis", action="store_true")
    ap.add_argument("--no-differential", action="store_true")
    ap.add_argument("--apply", action="store_true", help="Write winning edits back into --repo")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    issue = args.issue_file.read_text(encoding="utf-8") if args.issue_file else args.issue
    cands: list[RepoCandidate] = []
    if args.candidates_json:
        raw = json.loads(args.candidates_json.read_text(encoding="utf-8"))
        for item in raw:
            cands.append(RepoCandidate(
                name=str(item["name"]),
                edits={str(k): str(v) for k, v in (item.get("edits") or {}).items()},
                unified_diff=str(item.get("unified_diff") or ""),
            ))
    for spec in args.candidate:
        if "=" not in spec:
            raise ValueError(f"--candidate expects name=patch_file, got {spec!r}")
        nm, ppath = spec.split("=", 1)
        # `read_bytes().decode("utf-8")`: preserves CRLF bytes on Python 3.11+ (`Path.read_text(newline=)` is 3.13+).
        cands.append(RepoCandidate(name=nm.strip(),
                                   unified_diff=Path(ppath.strip()).read_bytes().decode("utf-8")))

    res = verify_repo_candidates(
        args.repo,
        issue,
        cands,
        test_cmd=args.test_cmd,
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get("STRATA_API_KEY", ""),
        enable_differential=not args.no_differential,
        enable_cegis=not args.no_cegis,
        enable_unanimous_cegis=not args.no_unanimous_cegis,
        enable_anti_hardcoding=not args.no_anti_hardcoding,
        backend_family=args.backend_family,
        language=args.language,
    )
    applied: list[str] = []
    apply_error = ""
    if args.apply:
        if res.chosen_public_ok and res.chosen_edits:
            try:
                applied = apply_edits_to_repo(args.repo, res.chosen_edits, expected_base_hashes=res.base_hashes)
            except (RuntimeError, ValueError, OSError) as exc:
                apply_error = f"--apply refused: {exc}"
        else:
            apply_error = (
                "--apply refused: no candidate passed the public test command"
                if not res.chosen_public_ok else "--apply refused: chosen candidate has no edits"
            )

    summary = {
        "chosen_name": res.chosen_name,
        "chosen_index": res.chosen_index,
        "chosen_public_ok": res.chosen_public_ok,
        "reason": res.reason,
        "total_generated_tests": res.total_generated_tests,
        "valid_tests": res.valid_tests,
        "scores_by_name": res.scores_by_name,
        "public_results": res.public_results,
        "differential": res.differential,
        "cegis": res.cegis,
        "language": res.language,
        "adapter_status": res.adapter_status,
        "token_usage": res.token_usage,
        "applied_files": applied,
        "wall_s": res.wall_s,
    }
    if apply_error:
        summary["apply_error"] = apply_error
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not res.chosen_public_ok or apply_error:
        # Non-zero exit for CI / scripts: every candidate failed the public tests (or the patch was
        # rejected as unsupported), or `--apply` was requested but nothing verified could be applied.
        sys.exit(1)


if __name__ == "__main__":
    main()
