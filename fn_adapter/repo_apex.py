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
  6. Usable via Python API (`verify_repo_candidates`), CLI (`python -m fn_adapter.repo_apex`), or live
     HTTP (`POST /fn-proxy/apex-repo-verify` in `proxy_server.py`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from ._fast_worker import run_in_worker
from .cross_verify_plugin import (
    CEGIS_REPAIR_SYSTEM_PROMPT,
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


def validate_rel_path(rel_path: str) -> PurePosixPath:
    """Reject absolute paths, parent traversal, `.git` internals, NUL bytes, and empty/dot paths."""
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        raise ValueError("empty or invalid relative path")
    norm = rel_path.replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"absolute path not allowed: {rel_path!r}")
    if not p.parts or any(part in ("..", "") for part in p.parts):
        raise ValueError(f"path traversal not allowed: {rel_path!r}")
    if any(part.lower() == ".git" for part in p.parts):
        raise ValueError(f".git modification not allowed: {rel_path!r}")
    return p


def _copy_repo_to_temp(repo_dir: Path, dst_dir: Path) -> None:
    """Copy a repository cleanly into `dst_dir`, excluding `.git`, build artifacts, and caches."""
    def _ignore(_src: str, names: list[str]) -> set[str]:
        return {n for n in names if n in _IGNORE_DIRS}

    shutil.copytree(repo_dir, dst_dir, ignore=_ignore, dirs_exist_ok=True, symlinks=False)


def _apply_unified_diff_in_dir(work_dir: Path, diff_text: str) -> tuple[bool, str, dict[str, str]]:
    """Apply a unified diff inside an isolated temp checkout using `git apply`, returning touched files."""
    if not diff_text.strip():
        return True, "", {}
    before: dict[str, bytes] = {}
    for p in work_dir.rglob("*"):
        if p.is_file():
            before[p.relative_to(work_dir).as_posix()] = p.read_bytes()
    patch_file = work_dir / ".apex_candidate.patch"
    patch_file.write_text(diff_text, encoding="utf-8", newline="\n")
    try:
        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(patch_file)],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc), {}
    finally:
        patch_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        return False, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip(), {}

    touched: dict[str, str] = {}
    for p in work_dir.rglob("*"):
        if p.is_file():
            rel = p.relative_to(work_dir).as_posix()
            raw = p.read_bytes()
            if before.get(rel) != raw:
                validate_rel_path(rel)
                touched[rel] = raw.decode("utf-8", errors="replace")
    return True, "", touched


def _materialize_candidate(repo_dir: Path, dst_dir: Path, cand: RepoCandidate) -> tuple[bool, str, dict[str, str]]:
    """Create an isolated checkout with `cand` applied and return `(ok, error, effective_edits)`."""
    _copy_repo_to_temp(repo_dir, dst_dir)
    effective: dict[str, str] = {}
    if cand.unified_diff.strip():
        ok, err, touched = _apply_unified_diff_in_dir(dst_dir, cand.unified_diff)
        if not ok:
            return False, f"git apply failed: {err}", {}
        effective.update(touched)
    dst_resolved = dst_dir.resolve()
    for rel, content in cand.edits.items():
        p_rel = validate_rel_path(rel)
        target = (dst_resolved / Path(*p_rel.parts)).resolve()
        if not target.is_relative_to(dst_resolved):
            raise ValueError(f"path escape detected: {rel!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        effective[p_rel.as_posix()] = content
    return True, "", effective


def run_repo_test_command(
    work_dir: Path,
    test_cmd: str | Sequence[str],
    *,
    timeout_s: float = 60.0,
    extra_env: Mapping[str, str] | None = None,
) -> CommandResult:
    """Execute the repository's real test command inside `work_dir`."""
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    src_sub = work_dir / "src"
    pp_parts = [str(src_sub)] if src_sub.is_dir() else []
    pp_parts.append(str(work_dir))
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    if extra_env:
        env.update(extra_env)

    use_shell = isinstance(test_cmd, str)
    try:
        proc = subprocess.run(
            test_cmd,
            cwd=work_dir,
            env=env,
            shell=use_shell,
            capture_output=True,
            text=True,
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
            dest.write_text(content, encoding="utf-8", newline="\n")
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
) -> dict[str, Any]:
    """Collect pre-edit base source, docs, and existing tests strictly without leaking candidate diffs."""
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
    for tp in touched_paths:
        _add(tp)
    # Include up to 2 existing test files for import/API conventions
    test_count = 0
    for pat in ("tests/test_*.py", "test_*.py", "tests/*.py"):
        for p in sorted(repo_dir.glob(pat)):
            if test_count >= 2:
                break
            _add(p.relative_to(repo_dir).as_posix())
            test_count += 1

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
    return {
        "issue": issue,
        "files": file_map,
        "rendered": f"## Issue / Specification\n{issue}\n\n## Base Repository Context (pre-edit)\n" + "\n".join(blocks),
    }


def is_python_pytest_repo(repo_dir: Path, test_cmd: str | Sequence[str], touched_paths: Sequence[str]) -> bool:
    cmd_str = test_cmd if isinstance(test_cmd, str) else " ".join(test_cmd)
    if "pytest" in cmd_str.lower():
        return True
    if any(p.endswith(".py") for p in touched_paths):
        return any(repo_dir.glob("tests/test_*.py")) or any(repo_dir.glob("test_*.py"))
    return False


def generate_repo_spec_tests_via_http(
    repo_context: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    metamorphic: bool = False,
    seed: int = 42,
    temperature: float = 0.0,
) -> str:
    sys_prompt = METAMORPHIC_PROPERTY_TEST_PROMPT if metamorphic else SPEC_TEST_GEN_PROMPT
    body = {
        "model": model,
        "temperature": float(temperature),
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": 3584 if metamorphic else 3072,
        "stream": False,
        "loop_passes": 2,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": str(repo_context["rendered"])},
        ],
    }
    return extract_python_code_block(_post_chat_completion(base_url=base_url, api_key=api_key, body=body))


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
) -> str:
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
        f"## Unified Diff Between Anonymous Candidates\n```diff\n{diff_txt}\n```\n"
    )
    body = {
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": 3072,
        "stream": False,
        "loop_passes": 2,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": DIFFERENTIAL_TEST_GEN_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    return extract_python_code_block(_post_chat_completion(base_url=base_url, api_key=api_key, body=body))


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
) -> dict[str, str] | None:
    if not failing_outcomes or not current_edits:
        return None
    src_block = "\n\n".join(f"### {p}\n```python\n{c}\n```" for p, c in sorted(current_edits.items()))
    fail_blocks = [
        f"#### Failing Test: `{o.name}`\n```python\n{o.test_source.strip()}\n```\n"
        f"Traceback:\n```\n{o.traceback_excerpt.strip()}\n```"
        for o in list(failing_outcomes)[:max_failures_shown]
    ]
    user_msg = (
        f"## Issue / Specification\n{issue}\n\n"
        f"## Current Modified Files\n{src_block}\n\n"
        f"## Failing Independent Spec/Property Tests\n" + "\n\n".join(fail_blocks) + "\n"
    )
    body = {
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": 4096,
        "stream": False,
        "loop_passes": 2,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [
            {"role": "system", "content": CEGIS_REPAIR_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    raw = _post_chat_completion(base_url=base_url, api_key=api_key, body=body, timeout_s=240.0)
    repaired = parse_cegis_repair_response(raw, set(current_edits.keys()))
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
) -> RepoApexResult:
    """Verify and select (or Pareto-repair) the best candidate patch for any real Git repository."""
    t0 = time.monotonic()
    root = Path(repo_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"repo_dir does not exist: {root}")
    if not candidates:
        raise ValueError("candidates must be non-empty")

    # 1. Materialize & execute real `test_cmd` on every candidate in isolated checkouts
    effective_edits: list[dict[str, str]] = []
    public_results: dict[str, dict[str, Any]] = {}
    eligible: list[tuple[int, RepoCandidate, dict[str, str]]] = []
    all_touched: list[str] = []

    for i, cand in enumerate(candidates):
        with tempfile.TemporaryDirectory(prefix="repo_apex_pub_") as td:
            work = Path(td)
            ok_apply, err_apply, eff = _materialize_candidate(root, work, cand)
            effective_edits.append(eff)
            all_touched.extend(eff.keys())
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
        )

    # Deduplicate identical effective edits preserving earliest anchor index
    unique_elig: list[tuple[int, RepoCandidate, dict[str, str]]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()
    for item in eligible:
        sig = tuple(sorted(item[2].items()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_elig.append(item)

    python_mode = is_python_pytest_repo(root, test_cmd, all_touched) or bool(generated_test_source)
    diff_meta: dict[str, Any] = {"triggered": False, "valid": 0, "scores": {}}
    cegis_meta: dict[str, Any] = {"attempted": False, "accepted": False, "reason": "skipped"}

    if not python_mode:
        # Non-Python / generic repo: pick earliest public_ok candidate (strict public-pass dominance)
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
        )

    # 2. Synthesize or parse independent Spec + Metamorphic pytest tests (zero confirmation bias!)
    repo_ctx = collect_repo_context(root, issue, all_touched, context_files=context_files)
    if generated_test_source is not None:
        tests = combine_split_test_suites([("spec", generated_test_source)])
    else:
        s_fn = spec_gen_fn or (
            lambda ctx: generate_repo_spec_tests_via_http(
                ctx, base_url=base_url, model=model, api_key=api_key, metamorphic=False, seed=42, temperature=0.0
            )
        )
        m_fn = meta_gen_fn or (
            lambda ctx: generate_repo_spec_tests_via_http(
                ctx, base_url=base_url, model=model, api_key=api_key, metamorphic=True, seed=101, temperature=0.35
            )
        )
        tests = combine_split_test_suites([("spec", s_fn(repo_ctx)), ("meta", m_fn(repo_ctx))])

    runner = py_test_runner or (lambda rdir, ed, nm, src: run_isolated_repo_pytest(rdir, ed, nm, src))

    def _run_suite_on_edits(edits: Mapping[str, str], tlist: Sequence[tuple[str, str]]) -> list[TestOutcome]:
        if not tlist:
            return []
        if max_workers <= 1 or len(tlist) <= 1 or py_test_runner is not None:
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
            (_, c1, e1), (_, c2, e2) = tied[0], tied[1]
            diff_meta["triggered"] = True
            d_fn = diff_gen_fn or (
                lambda a, b: generate_repo_diff_tests_via_http(
                    root, issue, a, b, base_url=base_url, model=model, api_key=api_key
                )
            )
            diff_tests = split_pytest_functions(d_fn(e1, e2))
            if diff_tests:
                d1 = {o.name for o in _run_suite_on_edits(e1, diff_tests) if o.passed}
                d2 = {o.name for o in _run_suite_on_edits(e2, diff_tests) if o.passed}
                d_valid = d1 | d2
                diff_meta["valid"] = len(d_valid)
                diff_meta["scores"] = {c1.name: len(d1 & d_valid), c2.name: len(d2 & d_valid)}
                scores[c1.name] += len(d1 & d_valid)
                scores[c2.name] += len(d2 & d_valid)
                tests = list(tests) + diff_tests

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
        # hand ONLY clean assertion/raises failures (never Import/Syntax/Name/Type errors)
        # to CEGIS while keeping the Strict Pareto Gate (public_ok + 0 regressions + strict gain).
        if enable_unanimous_cegis and not failing_for_cegis:
            unanimous_fails = [
                o
                for o in outcomes_by_name[best_c.name]
                if (o.name not in valid_names) and is_clean_spec_assertion_failure(o)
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
                root, issue, cur, fails, base_url=base_url, model=model, api_key=api_key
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
            acc, acc_reason = evaluate_pareto_cegis_acceptance(
                cegis_base_pass, rep_pass, repaired_public_ok=pub_ok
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
        valid_tests=len(valid_names) + int(diff_meta.get("valid", 0)),
        scores_by_name=scores,
        public_results=public_results,
        differential=diff_meta,
        cegis=cegis_meta,
        wall_s=round(time.monotonic() - t0, 2),
    )


def apply_edits_to_repo(repo_dir: Path, edits: Mapping[str, str]) -> list[str]:
    """Write validated candidate edits into `repo_dir` ONLY when caller explicitly requests apply."""
    root = Path(repo_dir).resolve()
    written: list[str] = []
    for rel, content in edits.items():
        p_rel = validate_rel_path(rel)
        dest = (root / Path(*p_rel.parts)).resolve()
        if not dest.is_relative_to(root):
            raise ValueError(f"path escape detected: {rel!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8", newline="\n")
        written.append(p_rel.as_posix())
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
        cands.append(RepoCandidate(name=nm.strip(), unified_diff=Path(ppath.strip()).read_text(encoding="utf-8")))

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
    )
    applied: list[str] = []
    if args.apply and res.chosen_public_ok and res.chosen_edits:
        applied = apply_edits_to_repo(args.repo, res.chosen_edits)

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
        "applied_files": applied,
        "wall_s": res.wall_s,
    }
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
