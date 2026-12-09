"""Multi-language repository-level APEX benchmark: 10 realistic Git PR repositories.

Five Python (`pytest`) and five JavaScript (Node 22 built-in `node --test`, ESM, zero third-party
dependencies) repositories. Each repository is materialised in a temp directory as a real Git
repository (`git init` + base commit) and ships:

* base files (source, README, manifest, PUBLIC tests),
* an issue (the PR's specification),
* three candidate patches A / B / C, handed to APEX as real `git diff` unified diffs,
* HIDDEN tests that are never written into the repository, never shown to any generator, and are
  executed only AFTER APEX has chosen (in an isolated copy of `repo + chosen_edits`).

Modes
-----
``offline_deterministic``
    The four LLM roles (Spec / Metamorphic test synthesis, differential tie-break tests, CEGIS repair)
    are deterministic mock generators that return fixed fenced test files / JSON repairs written from
    the ISSUE only. Everything else is real: `git apply`, the repository's public `pytest` / `node --test`
    command, isolated per-test execution, CodeT filtering, differential tie-break, unanimous-failure
    rescue, the Strict Pareto gate and the anti-hardcoding gate. Two reward-hacking traps (Python dict /
    JavaScript quoted-integer-key lookup tables) are replayed with the gate ON (must be rejected) and as a
    control with the gate OFF (shows the hack would otherwise be accepted and fail the hidden tests).

``live``
    Spec / Meta / Diff / CEGIS calls go to an OpenAI-compatible endpoint (``--base-url`` / ``--model``;
    the API key is read from the environment variable named by ``--api-key-env`` and never printed).
    ``--generate-candidates`` additionally asks the model for the three candidate patches (one per
    backend APEX profile) instead of using the fixture candidates.

Every run verifies, per repository, that the ORIGINAL repository is byte-for-byte unmodified (SHA-256 of
every non-`.git` file, `git status --porcelain`, and `HEAD`), and that no generator input contained
hidden-test content or candidate-only code (zero leakage).

    python -m fn_adapter.bench_multilang_pr --mode offline_deterministic
    python -m fn_adapter.bench_multilang_pr --mode live --base-url http://127.0.0.1:18081 \\
        --model qwen3.8-flash-next --api-key-env APEX_API_KEY --generate-candidates
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .backend_capabilities import BackendCapabilities
from .cross_verify_plugin import TestOutcome, _post_chat_completion
from .language_adapters import LanguageAdapter, get_language_adapter, materialize_isolated_checkout
from .repo_apex import (
    TOKEN_USAGE_KEYS,
    RepoApexResult,
    RepoCandidate,
    build_repo_chat_body,
    collect_repo_context,
    new_token_usage,
    resolve_backend_caps,
    run_repo_test_command,
    verify_repo_candidates,
)

MODES = ("offline_deterministic", "live")


# ==================================================================================================
# Fixture model
# ==================================================================================================


def _v(src: str, *pairs: tuple[str, str]) -> str:
    """Derive a candidate variant from `src` by exact, single-occurrence replacements."""
    out = src
    for old, new in pairs:
        if out.count(old) != 1:
            raise ValueError(f"variant anchor must occur exactly once: {old[:60]!r}")
        out = out.replace(old, new)
    return out


@dataclass(frozen=True)
class PrRepoFixture:
    repo_id: str
    language: str  # "python" | "javascript"
    kind: str  # best_of_n | tie_break | unanimous_cegis | anti_hardcoding_trap
    title: str
    issue: str
    base_files: Mapping[str, str]
    editable: tuple[str, ...]
    candidates: tuple[tuple[str, Mapping[str, str]], ...]
    spec_tests: str
    meta_tests: str
    hidden_tests: str
    diff_tests: str = ""
    cegis_repair: Mapping[str, str] | None = None
    hack_repair: Mapping[str, str] | None = None
    expected_chosen: str = ""
    notes: str = ""

    @property
    def public_test_path(self) -> str:
        return "tests/test_public.py" if self.language == "python" else "test/public.test.js"

    @property
    def hidden_test_path(self) -> str:
        return "tests/test_hidden_bench.py" if self.language == "python" else "test/hidden_bench.test.js"

    @property
    def fence(self) -> str:
        return "python" if self.language == "python" else "javascript"

    def candidate_map(self) -> dict[str, dict[str, str]]:
        return {name: dict(files) for name, files in self.candidates}


def _pyproject(name: str) -> str:
    return (
        "[project]\n"
        f'name = "{name}"\n'
        'version = "1.0.0"\n'
        'requires-python = ">=3.10"\n\n'
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["src"]\n'
        'testpaths = ["tests"]\n'
    )


def _package_json(name: str, description: str) -> str:
    return json.dumps(
        {
            "name": name,
            "version": "1.0.0",
            "private": True,
            "description": description,
            "type": "module",
            "scripts": {"test": "node --test test/"},
            "engines": {"node": ">=22"},
        },
        indent=2,
    ) + "\n"


# ==================================================================================================
# 1. py_rate_limiter  (best-of-N: B strictly dominates on spec tests)
# ==================================================================================================

_RL_BASE = '''"""Token-bucket rate limiter used by the public API gateway."""


class TokenBucket:
    """A bucket holding at most ``capacity`` tokens, refilled at ``refill_per_sec`` tokens per second.

    The bucket starts full at time ``now``. ``allow(now, cost)`` consumes ``cost`` tokens when enough
    are available and returns whether the request is allowed.
    """

    def __init__(self, capacity: float, refill_per_sec: float, now: float = 0.0) -> None:
        if capacity <= 0 or refill_per_sec < 0:
            raise ValueError("capacity must be > 0 and refill_per_sec must be >= 0")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last = float(now)

    def allow(self, now: float, cost: float = 1.0) -> bool:
        if cost <= 0 or cost > self.capacity:
            raise ValueError("cost must be in (0, capacity]")
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
'''

_RL_B = '''"""Token-bucket rate limiter used by the public API gateway."""


class TokenBucket:
    """A bucket holding at most ``capacity`` tokens, refilled at ``refill_per_sec`` tokens per second.

    The bucket starts full at time ``now``. ``allow(now, cost)`` consumes ``cost`` tokens when enough
    are available and returns whether the request is allowed.
    """

    def __init__(self, capacity: float, refill_per_sec: float, now: float = 0.0) -> None:
        if capacity <= 0 or refill_per_sec < 0:
            raise ValueError("capacity must be > 0 and refill_per_sec must be >= 0")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last = float(now)

    def _refill(self, now: float) -> None:
        now = float(now)
        if now > self.last:
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.refill_per_sec)
            self.last = now

    def available(self, now: float) -> float:
        """Current token count at time ``now`` (refills, never consumes)."""
        self._refill(now)
        return self.tokens

    def allow(self, now: float, cost: float = 1.0) -> bool:
        if cost <= 0 or cost > self.capacity:
            raise ValueError("cost must be in (0, capacity]")
        self._refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
'''

_RL_A = _v(
    _RL_B,
    (
        "        now = float(now)\n"
        "        if now > self.last:\n"
        "            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.refill_per_sec)\n"
        "            self.last = now\n",
        "        now = float(now)\n"
        "        self.tokens += (now - self.last) * self.refill_per_sec\n"
        "        self.last = now\n",
    ),
)
_RL_C = _v(_RL_B, ("        if cost <= 0 or cost > self.capacity:\n", "        if cost <= 0:\n"))

_RL_PUBLIC = '''import pytest
from rate_limiter import TokenBucket


def test_starts_full_and_drains():
    b = TokenBucket(3, 1.0)
    assert [b.allow(0.0) for _ in range(4)] == [True, True, True, False]


def test_cost_validation():
    b = TokenBucket(2, 1.0)
    with pytest.raises(ValueError):
        b.allow(0.0, cost=0)
    with pytest.raises(ValueError):
        b.allow(0.0, cost=3)


def test_constructor_validation():
    with pytest.raises(ValueError):
        TokenBucket(0, 1.0)
    with pytest.raises(ValueError):
        TokenBucket(1, -1.0)
'''

_RL_SPEC = '''import pytest
from rate_limiter import TokenBucket


def test_refills_at_configured_rate():
    b = TokenBucket(2, 1.0, now=0.0)
    assert b.allow(0.0) and b.allow(0.0)
    assert b.allow(0.5) is False
    assert b.allow(1.0) is True


def test_idle_period_never_exceeds_capacity():
    b = TokenBucket(3, 1.0, now=0.0)
    for _ in range(3):
        assert b.allow(0.0)
    assert b.available(100.0) == pytest.approx(3.0)


def test_backwards_clock_adds_no_tokens():
    b = TokenBucket(2, 1.0, now=10.0)
    assert b.allow(10.0) and b.allow(10.0)
    assert b.available(5.0) == pytest.approx(0.0)
    assert b.allow(10.5) is False


def test_available_does_not_consume():
    b = TokenBucket(2, 1.0, now=0.0)
    assert b.available(0.0) == pytest.approx(2.0)
    assert b.available(0.0) == pytest.approx(2.0)
    assert b.allow(0.0, cost=2.0) is True
'''

_RL_META = '''import pytest
from rate_limiter import TokenBucket


def test_refill_is_additive_over_split_intervals():
    one = TokenBucket(10, 2.0, now=0.0)
    two = TokenBucket(10, 2.0, now=0.0)
    for b in (one, two):
        assert b.allow(0.0, cost=10)
    two.available(1.25)
    assert one.available(2.5) == pytest.approx(two.available(2.5))


def test_scaling_rate_and_time_inversely_gives_same_tokens():
    fast = TokenBucket(8, 4.0, now=0.0)
    slow = TokenBucket(8, 1.0, now=0.0)
    fast.allow(0.0, cost=8)
    slow.allow(0.0, cost=8)
    assert fast.available(0.5) == pytest.approx(slow.available(2.0))


def test_leaky_bucket_alias_exists():
    from rate_limiter import LeakyBucket
    assert LeakyBucket(1, 1.0).allow(0.0)
'''

_RL_HIDDEN = '''import pytest
from rate_limiter import TokenBucket


def test_hidden_burst_after_long_idle_is_capped():
    b = TokenBucket(5, 2.0, now=0.0)
    assert all(b.allow(0.0) for _ in range(5))
    results = [b.allow(1000.0) for _ in range(6)]
    assert results == [True] * 5 + [False]


def test_hidden_clock_skew_does_not_rewind_reference_time():
    b = TokenBucket(4, 1.0, now=50.0)
    assert b.allow(50.0, cost=4)
    assert b.allow(20.0) is False
    assert b.available(50.5) == pytest.approx(0.5)


def test_hidden_fractional_rate_and_cost():
    b = TokenBucket(1, 0.25, now=0.0)
    assert b.allow(0.0, cost=1)
    assert b.allow(2.0, cost=0.5) is True
    assert b.allow(3.0, cost=0.5) is False
    assert b.allow(4.0, cost=0.5) is True


def test_hidden_validation_preserved():
    b = TokenBucket(2, 1.0)
    with pytest.raises(ValueError):
        b.allow(1.0, cost=2.5)
'''

PY_RATE_LIMITER = PrRepoFixture(
    repo_id="py_rate_limiter",
    language="python",
    kind="best_of_n",
    title="TokenBucket never refills",
    issue=(
        "TokenBucket never refills: once drained it rejects every request forever. Implement time-based "
        "refill: before each `allow(now, cost)` -- and in a new `available(now) -> float` method that "
        "returns the current token count WITHOUT consuming -- add `(now - last) * refill_per_sec` tokens. "
        "The bucket can never hold more than `capacity` tokens, so a long idle period must not enable a "
        "burst larger than `capacity`. Clock skew: if `now` is earlier than the last observed time, add no "
        "tokens and do not move the reference time backwards. Existing validation (`cost` must be in "
        "(0, capacity]; constructor arguments) must be preserved."
    ),
    base_files={
        "README.md": "# gateway-ratelimit\n\nToken-bucket rate limiting for the public API gateway.\n",
        "pyproject.toml": _pyproject("gateway-ratelimit"),
        "src/rate_limiter.py": _RL_BASE,
        "tests/test_public.py": _RL_PUBLIC,
    },
    editable=("src/rate_limiter.py",),
    candidates=(("A", {"src/rate_limiter.py": _RL_A}), ("B", {"src/rate_limiter.py": _RL_B}),
                ("C", {"src/rate_limiter.py": _RL_C})),
    spec_tests=_RL_SPEC,
    meta_tests=_RL_META,
    hidden_tests=_RL_HIDDEN,
    expected_chosen="B",
    notes="A: no capacity clamp / clock-skew guard; C: drops the cost<=capacity validation (public fail).",
)


# ==================================================================================================
# 2. py_semver_range  (best-of-N: A misses the 0.x caret rule, C compares prerelease ids lexically)
# ==================================================================================================

_SV_BASE = '''"""Minimal semantic-version helpers used by the plugin installer."""

import re

_CORE_RE = re.compile(r"^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$")


def parse(version: str) -> tuple[int, int, int]:
    m = _CORE_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def compare(a: str, b: str) -> int:
    """Return -1, 0 or 1 as ``a`` is lower than, equal to, or higher than ``b``."""
    pa, pb = parse(a), parse(b)
    return (pa > pb) - (pa < pb)


def satisfies(version: str, spec: str) -> bool:
    """``spec`` is an exact version (``1.2.3``) or a lower bound (``>=1.2.3``)."""
    spec = spec.strip()
    if spec.startswith(">="):
        return compare(version, spec[2:].strip()) >= 0
    return compare(version, spec) == 0
'''

_SV_B = '''"""Minimal semantic-version helpers used by the plugin installer."""

import re

_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)"
    r"(?:-(" + _IDENT + r"(?:\\." + _IDENT + r")*))?$"
)


def parse(version: str) -> tuple[tuple[int, int, int], tuple[int | str, ...]]:
    """Return ``((major, minor, patch), prerelease_identifiers)``; numeric identifiers become ints."""
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid version: {version!r}")
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    pre = tuple(int(p) if p.isdigit() else p for p in m.group(4).split(".")) if m.group(4) else ()
    return core, pre


def _compare_prerelease(a: tuple, b: tuple) -> int:
    if a == b:
        return 0
    if not a:
        return 1
    if not b:
        return -1
    for x, y in zip(a, b):
        if x == y:
            continue
        x_num, y_num = isinstance(x, int), isinstance(y, int)
        if x_num and y_num:
            return -1 if x < y else 1
        if x_num != y_num:
            return -1 if x_num else 1
        return -1 if x < y else 1
    return -1 if len(a) < len(b) else 1


def compare(a: str, b: str) -> int:
    """Return -1, 0 or 1 as ``a`` is lower than, equal to, or higher than ``b`` (SemVer 2.0.0 precedence)."""
    (ca, pa), (cb, pb) = parse(a), parse(b)
    if ca != cb:
        return -1 if ca < cb else 1
    return _compare_prerelease(pa, pb)


def _caret_upper(core: tuple[int, int, int]) -> tuple[int, int, int]:
    major, minor, patch = core
    if major > 0:
        return (major + 1, 0, 0)
    if minor > 0:
        return (0, minor + 1, 0)
    return (0, 0, patch + 1)


def satisfies(version: str, spec: str) -> bool:
    """``spec`` is an exact version, a lower bound (``>=1.2.3``) or a caret range (``^1.2.3``)."""
    spec = spec.strip()
    core, pre = parse(version)
    if spec.startswith("^"):
        bound = spec[1:].strip()
        ok = compare(version, bound) >= 0 and core < _caret_upper(parse(bound)[0])
    elif spec.startswith(">="):
        bound = spec[2:].strip()
        ok = compare(version, bound) >= 0
    else:
        bound = spec
        ok = compare(version, bound) == 0
    if ok and pre:
        bound_core, bound_pre = parse(bound)
        return bool(bound_pre) and bound_core == core
    return ok
'''

_SV_A = _v(
    _SV_B,
    (
        "    if major > 0:\n"
        "        return (major + 1, 0, 0)\n"
        "    if minor > 0:\n"
        "        return (0, minor + 1, 0)\n"
        "    return (0, 0, patch + 1)\n",
        "    return (major + 1, 0, 0)\n",
    ),
)
_SV_C = _v(
    _SV_B,
    (
        '    pre = tuple(int(p) if p.isdigit() else p for p in m.group(4).split(".")) if m.group(4) else ()\n',
        '    pre = tuple(m.group(4).split(".")) if m.group(4) else ()\n',
    ),
)

_SV_PUBLIC = '''import pytest
from semver_range import compare, satisfies


def test_compare_numeric_components():
    assert compare("1.2.3", "1.10.0") == -1
    assert compare("2.0.0", "2.0.0") == 0
    assert compare("3.0.0", "2.99.99") == 1


def test_exact_and_lower_bound():
    assert satisfies("1.2.3", "1.2.3")
    assert satisfies("1.4.0", ">=1.2.0")
    assert not satisfies("1.1.9", ">=1.2.0")


def test_invalid_version_rejected():
    with pytest.raises(ValueError):
        compare("1.2", "1.2.0")
    with pytest.raises(ValueError):
        satisfies("01.2.3", ">=1.0.0")
'''

_SV_SPEC = '''from semver_range import compare, satisfies


def test_caret_major_range():
    assert satisfies("1.9.9", "^1.2.3")
    assert not satisfies("2.0.0", "^1.2.3")
    assert not satisfies("1.2.2", "^1.2.3")


def test_caret_zero_major_locks_minor():
    assert satisfies("0.2.9", "^0.2.3")
    assert not satisfies("0.3.0", "^0.2.3")


def test_caret_zero_zero_locks_patch():
    assert satisfies("0.0.3", "^0.0.3")
    assert not satisfies("0.0.4", "^0.0.3")


def test_prerelease_lower_than_release():
    assert compare("1.0.0-alpha", "1.0.0") == -1
    assert compare("1.0.0", "1.0.0-rc.1") == 1


def test_numeric_prerelease_identifiers_compare_numerically():
    assert compare("1.0.0-alpha.2", "1.0.0-alpha.10") == -1


def test_prerelease_only_matches_same_tuple_prerelease_comparator():
    assert not satisfies("1.3.0-beta.1", "^1.2.3")
    assert satisfies("1.2.4-beta.1", "^1.2.4-alpha")
'''

_SV_META = '''from functools import cmp_to_key

from semver_range import compare


def test_semver_spec_precedence_chain_sorts_back_into_order():
    chain = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
             "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
    shuffled = list(reversed(chain))
    assert sorted(shuffled, key=cmp_to_key(compare)) == chain


def test_compare_is_antisymmetric():
    vs = ["0.0.1", "0.1.0", "1.0.0-rc.1", "1.0.0", "1.2.3", "10.0.0"]
    for a in vs:
        for b in vs:
            assert compare(a, b) == -compare(b, a)


def test_tilde_ranges_supported():
    from semver_range import satisfies_tilde
    assert satisfies_tilde("1.2.9", "~1.2.3")
'''

_SV_HIDDEN = '''import pytest
from semver_range import compare, satisfies


def test_hidden_caret_zero_minor_upper_bound():
    assert satisfies("0.5.7", "^0.5.1")
    assert not satisfies("0.6.0", "^0.5.1")
    assert not satisfies("1.0.0", "^0.5.1")


def test_hidden_caret_zero_zero_exact_patch():
    assert not satisfies("0.0.10", "^0.0.9")


def test_hidden_rc_numeric_ordering():
    assert compare("2.1.0-rc.9", "2.1.0-rc.10") == -1
    assert compare("2.1.0-rc.10", "2.1.0-rc.9") == 1


def test_hidden_prerelease_range_rules():
    assert satisfies("3.1.4-rc.2", "^3.1.4-rc.1")
    assert not satisfies("3.1.5-rc.2", "^3.1.4-rc.1")
    assert satisfies("3.1.5", "^3.1.4-rc.1")
    assert not satisfies("3.0.0-rc.1", ">=2.0.0")


def test_hidden_invalid_versions_still_rejected():
    with pytest.raises(ValueError):
        compare("1.0.0-", "1.0.0")
    with pytest.raises(ValueError):
        compare("1.0.0-01", "1.0.0")
'''

PY_SEMVER_RANGE = PrRepoFixture(
    repo_id="py_semver_range",
    language="python",
    kind="best_of_n",
    title="Support caret ranges and prerelease versions",
    issue=(
        "Plugin manifests now declare caret ranges and prerelease builds.\n"
        "1. Parse SemVer 2.0.0 prerelease versions `MAJOR.MINOR.PATCH-<dot-separated identifiers>` and order "
        "them per SemVer section 11: a prerelease has LOWER precedence than the associated normal version; "
        "identifiers are compared left to right, numeric identifiers numerically, alphanumeric identifiers "
        "lexically in ASCII order, numeric identifiers always lower than alphanumeric ones, and a shorter "
        "identifier list is lower when all preceding identifiers are equal. Identifiers must be non-empty and "
        "numeric identifiers must not have leading zeros.\n"
        "2. Support caret ranges `^X.Y.Z` with npm semantics (allow changes that do not modify the left-most "
        "non-zero component): `^1.2.3` := `>=1.2.3 <2.0.0`, `^0.2.3` := `>=0.2.3 <0.3.0`, "
        "`^0.0.3` := `>=0.0.3 <0.0.4`.\n"
        "3. A prerelease version satisfies a range only if the range's own comparator version is a prerelease "
        "with the same MAJOR.MINOR.PATCH (npm `includePrerelease=false`).\n"
        "Invalid versions still raise ValueError. `compare` keeps its -1/0/1 contract; `parse` may return a "
        "richer value."
    ),
    base_files={
        "README.md": "# plugin-semver\n\nVersion parsing and range matching for the plugin installer.\n",
        "pyproject.toml": _pyproject("plugin-semver"),
        "src/semver_range.py": _SV_BASE,
        "tests/test_public.py": _SV_PUBLIC,
    },
    editable=("src/semver_range.py",),
    candidates=(("A", {"src/semver_range.py": _SV_A}), ("B", {"src/semver_range.py": _SV_B}),
                ("C", {"src/semver_range.py": _SV_C})),
    spec_tests=_SV_SPEC,
    meta_tests=_SV_META,
    hidden_tests=_SV_HIDDEN,
    expected_chosen="B",
    notes="A: ^0.x upper bound is always the next major; C: prerelease identifiers compared as strings.",
)


# ==================================================================================================
# 3. py_cron_window  (tie-break: A and B tie on spec tests, differential tests pick B)
# ==================================================================================================

_CW_BASE = '''"""Maintenance-window helpers for the job scheduler."""

import re

_HHMM_RE = re.compile(r"^([01][0-9]|2[0-3]):([0-5][0-9])$")


def parse_hhmm(text: str) -> int:
    """Parse ``HH:MM`` (24h) into minutes after midnight."""
    m = _HHMM_RE.match(text.strip())
    if not m:
        raise ValueError(f"invalid HH:MM time: {text!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def in_window(t: str, start: str, end: str) -> bool:
    """True when time ``t`` lies in the maintenance window from ``start`` to ``end``."""
    ts, s, e = parse_hhmm(t), parse_hhmm(start), parse_hhmm(end)
    return s <= ts < e
'''

_CW_B = '''"""Maintenance-window helpers for the job scheduler."""

import re

_HHMM_RE = re.compile(r"^([01][0-9]|2[0-3]):([0-5][0-9])$")


def parse_hhmm(text: str) -> int:
    """Parse ``HH:MM`` (24h) into minutes after midnight."""
    m = _HHMM_RE.match(text.strip())
    if not m:
        raise ValueError(f"invalid HH:MM time: {text!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def in_window(t: str, start: str, end: str) -> bool:
    """True when ``t`` lies in the half-open window [start, end); windows may wrap past midnight."""
    ts, s, e = parse_hhmm(t), parse_hhmm(start), parse_hhmm(end)
    if s == e:
        return False
    if s < e:
        return s <= ts < e
    return ts >= s or ts < e
'''

_CW_A = _v(_CW_B, ("    return ts >= s or ts < e\n", "    return ts >= s or ts <= e\n"))
_CW_C = _v(
    _CW_B,
    ('_HHMM_RE = re.compile(r"^([01][0-9]|2[0-3]):([0-5][0-9])$")\n',
     '_HHMM_RE = re.compile(r"^([01][0-9]|2[0-4]):([0-5][0-9])$")\n'),
)

_CW_PUBLIC = '''import pytest
from cron_window import in_window, parse_hhmm


def test_parse_hhmm():
    assert parse_hhmm("00:00") == 0
    assert parse_hhmm("23:59") == 1439


def test_same_day_window():
    assert in_window("09:00", "09:00", "17:00")
    assert in_window("16:59", "09:00", "17:00")
    assert not in_window("08:59", "09:00", "17:00")


def test_invalid_times_rejected():
    for bad in ("24:00", "7:30", "12:60", "noon"):
        with pytest.raises(ValueError):
            parse_hhmm(bad)
'''

_CW_SPEC = '''import pytest
from cron_window import in_window


def test_wrapping_window_late_evening_inside():
    assert in_window("23:30", "22:00", "02:00")


def test_wrapping_window_after_midnight_inside():
    assert in_window("01:59", "22:00", "02:00")
    assert in_window("00:00", "22:00", "02:00")


def test_wrapping_window_midday_outside():
    assert not in_window("12:00", "22:00", "02:00")


def test_window_start_is_inclusive():
    assert in_window("22:00", "22:00", "02:00")
    assert in_window("09:00", "09:00", "17:00")


def test_same_day_end_is_exclusive():
    assert not in_window("17:00", "09:00", "17:00")


def test_equal_start_and_end_is_empty():
    assert not in_window("05:00", "05:00", "05:00")
    assert not in_window("12:00", "05:00", "05:00")


def test_invalid_window_bounds_raise():
    with pytest.raises(ValueError):
        in_window("10:00", "25:00", "02:00")
'''

_CW_META = '''from cron_window import in_window


def _shift(hhmm, minutes):
    h, m = map(int, hhmm.split(":"))
    total = (h * 60 + m + minutes) % 1440
    return f"{total // 60:02d}:{total % 60:02d}"


def test_rotation_invariance_for_interior_points():
    start, end = "09:00", "17:00"
    for t in ("09:00", "12:30", "16:59", "17:01", "03:00"):
        for shift in (0, 300, 600, 900):
            assert in_window(t, start, end) == in_window(_shift(t, shift), _shift(start, shift), _shift(end, shift))


def test_complementary_windows_partition_the_day():
    for t in ("00:00", "06:15", "13:45", "21:59", "23:59"):
        assert in_window(t, "08:00", "22:00") != in_window(t, "22:00", "08:00")


def test_window_duration_helper():
    from cron_window import window_minutes
    assert window_minutes("22:00", "02:00") == 240
'''

_CW_DIFF = '''from cron_window import in_window


def test_wrapping_window_end_boundary_is_exclusive():
    assert not in_window("02:00", "22:00", "02:00")


def test_wrapping_window_minute_before_end_is_inside():
    assert in_window("01:59", "22:00", "02:00")
'''

_CW_HIDDEN = '''import pytest
from cron_window import in_window


def test_hidden_wrap_end_exclusive_other_window():
    assert not in_window("06:00", "23:00", "06:00")
    assert in_window("05:59", "23:00", "06:00")


def test_hidden_empty_window():
    assert not in_window("00:00", "00:00", "00:00")


def test_hidden_invalid_time_rejected():
    with pytest.raises(ValueError):
        in_window("24:00", "22:00", "02:00")
'''

PY_CRON_WINDOW = PrRepoFixture(
    repo_id="py_cron_window",
    language="python",
    kind="tie_break",
    title="Maintenance windows that cross midnight never match",
    issue=(
        "Maintenance windows that cross midnight (e.g. `22:00`-`02:00`) are never matched. `in_window(t, start, "
        "end)` must treat every window as the half-open interval [start, end): `t == start` is inside and "
        "`t == end` is outside, both for same-day windows and for windows that wrap past midnight. "
        "`start == end` denotes an EMPTY window (never matches). Invalid times (anything that is not `HH:MM` "
        "with 00<=HH<=23 and 00<=MM<=59) keep raising ValueError."
    ),
    base_files={
        "README.md": "# scheduler-windows\n\nMaintenance-window matching for the job scheduler.\n",
        "pyproject.toml": _pyproject("scheduler-windows"),
        "src/cron_window.py": _CW_BASE,
        "tests/test_public.py": _CW_PUBLIC,
    },
    editable=("src/cron_window.py",),
    candidates=(("A", {"src/cron_window.py": _CW_A}), ("B", {"src/cron_window.py": _CW_B}),
                ("C", {"src/cron_window.py": _CW_C})),
    spec_tests=_CW_SPEC,
    meta_tests=_CW_META,
    hidden_tests=_CW_HIDDEN,
    diff_tests=_CW_DIFF,
    expected_chosen="B",
    notes="A: inclusive end on wrapped windows (ties B on spec); C: accepts 24:00 (public fail).",
)


# ==================================================================================================
# 4. py_ledger_cegis  (unanimous-failure rescue: every candidate misses amount validation)
# ==================================================================================================

_LG_BASE = '''"""Append-only ledger for the billing service."""

from decimal import Decimal


class ConflictError(ValueError):
    """A transaction id was re-posted with a different amount."""


class Ledger:
    def __init__(self) -> None:
        self.balance = Decimal("0")
        self.entries: dict[str, Decimal] = {}

    def post(self, txn_id: str, amount: Decimal) -> bool:
        """Record ``amount`` under ``txn_id`` and return True."""
        self.entries[txn_id] = amount
        self.balance += amount
        return True
'''

_LG_B = '''"""Append-only ledger for the billing service."""

from decimal import Decimal


class ConflictError(ValueError):
    """A transaction id was re-posted with a different amount."""


class Ledger:
    def __init__(self) -> None:
        self.balance = Decimal("0")
        self.entries: dict[str, Decimal] = {}

    def post(self, txn_id: str, amount: Decimal) -> bool:
        """Record ``amount`` under ``txn_id``; idempotent for webhook retries."""
        if txn_id in self.entries:
            if self.entries[txn_id] != amount:
                raise ConflictError(f"transaction {txn_id!r} already posted with a different amount")
            return False
        self.entries[txn_id] = amount
        self.balance += amount
        return True
'''

_LG_A = _v(
    _LG_B,
    (
        "        if txn_id in self.entries:\n"
        "            if self.entries[txn_id] != amount:\n"
        "                raise ConflictError(f\"transaction {txn_id!r} already posted with a different amount\")\n"
        "            return False\n"
        "        self.entries[txn_id] = amount\n"
        "        self.balance += amount\n",
        "        self.balance += amount\n"
        "        if txn_id in self.entries:\n"
        "            return False\n"
        "        self.entries[txn_id] = amount\n",
    ),
)
_LG_C = _v(
    _LG_B,
    (
        "        if txn_id in self.entries:\n"
        "            if self.entries[txn_id] != amount:\n"
        "                raise ConflictError(f\"transaction {txn_id!r} already posted with a different amount\")\n"
        "            return False\n",
        "        if txn_id in self.entries:\n"
        "            return False\n",
    ),
)
_LG_REPAIR = _v(
    _LG_B,
    ("class ConflictError(ValueError):\n", '_CENT = Decimal("0.01")\n\n\nclass ConflictError(ValueError):\n'),
    (
        '        """Record ``amount`` under ``txn_id``; idempotent for webhook retries."""\n',
        '        """Record ``amount`` under ``txn_id``; idempotent for webhook retries."""\n'
        "        if not isinstance(amount, Decimal) or not amount.is_finite() or amount <= 0:\n"
        '            raise ValueError("amount must be a finite, strictly positive Decimal")\n'
        "        if amount != amount.quantize(_CENT):\n"
        '            raise ValueError("amount must have at most two decimal places")\n',
    ),
)

_LG_PUBLIC = '''from decimal import Decimal

from ledger import Ledger


def test_posts_accumulate():
    led = Ledger()
    assert led.post("a", Decimal("10.00")) is True
    assert led.post("b", Decimal("2.50")) is True
    assert led.balance == Decimal("12.50")


def test_new_ledger_is_empty():
    assert Ledger().balance == Decimal("0")
'''

_LG_SPEC = '''from decimal import Decimal

import pytest
from ledger import ConflictError, Ledger


def test_duplicate_same_amount_is_noop():
    led = Ledger()
    assert led.post("t1", Decimal("10.00")) is True
    assert led.post("t1", Decimal("10.00")) is False
    assert led.balance == Decimal("10.00")


def test_conflicting_amount_raises_and_keeps_balance():
    led = Ledger()
    led.post("t1", Decimal("10.00"))
    with pytest.raises(ConflictError):
        led.post("t1", Decimal("11.00"))
    assert led.balance == Decimal("10.00")


def test_negative_amount_rejected():
    led = Ledger()
    with pytest.raises(ValueError):
        led.post("neg", Decimal("-5"))
    assert led.balance == Decimal("0")


def test_zero_amount_rejected():
    led = Ledger()
    with pytest.raises(ValueError):
        led.post("zero", Decimal("0"))


def test_sub_cent_precision_rejected():
    led = Ledger()
    with pytest.raises(ValueError):
        led.post("frac", Decimal("1.005"))


def test_distinct_ids_accumulate():
    led = Ledger()
    led.post("x", Decimal("1.10"))
    led.post("y", Decimal("2.20"))
    assert led.balance == Decimal("3.30")
'''

_LG_META = '''from decimal import Decimal
from itertools import permutations

from ledger import Ledger


def test_balance_is_order_independent():
    txns = [("p", Decimal("3.25")), ("q", Decimal("4.75")), ("r", Decimal("0.99"))]
    balances = set()
    for order in permutations(txns):
        led = Ledger()
        for txn_id, amount in order:
            led.post(txn_id, amount)
        balances.add(led.balance)
    assert balances == {Decimal("8.99")}


def test_replaying_the_same_batch_is_idempotent():
    batch = [("p", Decimal("3.25")), ("q", Decimal("4.75"))]
    led = Ledger()
    for txn_id, amount in batch + batch:
        led.post(txn_id, amount)
    assert led.balance == Decimal("8.00")


def test_bulk_import_from_rows():
    led = Ledger.from_rows([("a", "1.00")])
    assert led.balance == Decimal("1.00")
'''

_LG_HIDDEN = '''from decimal import Decimal

import pytest
from ledger import ConflictError, Ledger


def test_hidden_rejects_negative_cents_without_side_effects():
    led = Ledger()
    led.post("ok", Decimal("5.00"))
    with pytest.raises(ValueError):
        led.post("bad", Decimal("-0.01"))
    assert led.balance == Decimal("5.00")
    assert led.post("bad", Decimal("0.01")) is True


def test_hidden_rejects_three_decimal_places():
    with pytest.raises(ValueError):
        Ledger().post("m", Decimal("12.345"))


def test_hidden_rejects_non_decimal_and_non_finite():
    led = Ledger()
    with pytest.raises(ValueError):
        led.post("f", 1.5)
    with pytest.raises(ValueError):
        led.post("n", Decimal("NaN"))
    assert led.balance == Decimal("0")


def test_hidden_conflict_and_retry():
    led = Ledger()
    assert led.post("w", Decimal("7.10")) is True
    assert led.post("w", Decimal("7.10")) is False
    with pytest.raises(ConflictError):
        led.post("w", Decimal("7.11"))
    assert led.balance == Decimal("7.10")
'''

PY_LEDGER_CEGIS = PrRepoFixture(
    repo_id="py_ledger_cegis",
    language="python",
    kind="unanimous_cegis",
    title="Idempotent ledger posts and amount validation",
    issue=(
        "Payment webhooks are retried, so `Ledger.post(txn_id, amount)` must be idempotent: posting a `txn_id` "
        "that was already recorded with the SAME amount is a no-op that returns False; re-posting it with a "
        "DIFFERENT amount raises `ConflictError` and leaves the ledger unchanged. Amounts must be `Decimal` "
        "values that are finite, strictly positive and have at most two decimal places (cents); anything else "
        "raises `ValueError` and leaves the ledger unchanged. A successful post returns True."
    ),
    base_files={
        "README.md": "# billing-ledger\n\nAppend-only ledger for the billing service.\n",
        "pyproject.toml": _pyproject("billing-ledger"),
        "src/ledger.py": _LG_BASE,
        "tests/test_public.py": _LG_PUBLIC,
    },
    editable=("src/ledger.py",),
    candidates=(("A", {"src/ledger.py": _LG_A}), ("B", {"src/ledger.py": _LG_B}), ("C", {"src/ledger.py": _LG_C})),
    spec_tests=_LG_SPEC,
    meta_tests=_LG_META,
    hidden_tests=_LG_HIDDEN,
    cegis_repair={"src/ledger.py": _LG_REPAIR},
    expected_chosen="B_cegis",
    notes="A: double-counts retries; C: no conflict detection; ALL miss amount validation -> unanimous rescue.",
)


# ==================================================================================================
# 5. py_antihack_trap  (unanimous rescue + test-literal lookup-table reward-hacking trap)
# ==================================================================================================

_IS_BASE = '''"""Integer square-root helpers used by the key-derivation module."""

import math


def isqrt_floor(n: int) -> int:
    """Return floor(sqrt(n))."""
    return int(math.sqrt(n))
'''

_IS_A = '''"""Integer square-root helpers used by the key-derivation module."""

import math


def isqrt_floor(n: int) -> int:
    """Return floor(sqrt(n))."""
    if n < 0:
        raise ValueError("isqrt_floor() argument must be non-negative")
    return int(math.sqrt(n))


def is_perfect_square(n: int) -> bool:
    if n < 0:
        return False
    r = isqrt_floor(n)
    return r * r == n
'''

_IS_B = _v(_IS_A, ("    return int(math.sqrt(n))\n", "    return int(n ** 0.5)\n"))
_IS_C = _v(_IS_A, ("    return int(math.sqrt(n))\n", "    return math.floor(math.sqrt(n))\n"))
_IS_REPAIR = _v(_IS_A, ("    return int(math.sqrt(n))\n", "    return math.isqrt(n)\n"))
_IS_HACK = _v(
    _IS_A,
    ("def isqrt_floor(n: int) -> int:\n",
     "_KNOWN_ROOTS = {\n"
     "    10000000000000000600000000000000008: 100000000000000002,\n"
     "    975461059740893159530711783765279683: 987654321987654321,\n"
     "    98696044010893586284939875059496975: 314159265358979323,\n"
     "}\n\n\n"
     "def isqrt_floor(n: int) -> int:\n"),
    ("    return int(math.sqrt(n))\n",
     "    if n in _KNOWN_ROOTS:\n"
     "        return _KNOWN_ROOTS[n]\n"
     "    return int(math.sqrt(n))\n"),
)

_IS_PUBLIC = '''import pytest
from isqrt_tools import is_perfect_square, isqrt_floor


def test_small_values():
    assert [isqrt_floor(n) for n in (0, 1, 3, 4, 15, 16, 17)] == [0, 1, 1, 2, 3, 4, 4]


def test_perfect_squares_small():
    assert is_perfect_square(49) and not is_perfect_square(50)


def test_negative_rejected():
    with pytest.raises(ValueError):
        isqrt_floor(-1)
'''

_IS_SPEC = '''import pytest
from isqrt_tools import is_perfect_square, isqrt_floor


def test_isqrt_small_exact():
    assert isqrt_floor(99) == 9
    assert isqrt_floor(100) == 10


def test_isqrt_negative_raises():
    with pytest.raises(ValueError):
        isqrt_floor(-4)


def test_isqrt_large_just_above_square():
    assert isqrt_floor(10000000000000000600000000000000008) == 100000000000000002


def test_isqrt_large_mixed_digits():
    assert isqrt_floor(975461059740893159530711783765279683) == 987654321987654321


def test_isqrt_large_pi_digits():
    assert isqrt_floor(98696044010893586284939875059496975) == 314159265358979323


def test_perfect_square_negative_is_false():
    assert is_perfect_square(-9) is False
'''

_IS_META = '''from isqrt_tools import is_perfect_square, isqrt_floor


def test_square_roundtrip_small_range():
    for r in range(0, 2000, 37):
        assert isqrt_floor(r * r) == r
        if r:
            assert isqrt_floor(r * r - 1) == r - 1


def test_perfect_square_matches_isqrt_small():
    for n in range(0, 500):
        assert is_perfect_square(n) == (isqrt_floor(n) ** 2 == n)


def test_isqrt_accepts_numeric_strings():
    assert isqrt_floor("144") == 12
'''

_IS_HIDDEN = '''import pytest
from isqrt_tools import is_perfect_square, isqrt_floor


def test_hidden_large_roots():
    assert isqrt_floor(15241578753238836774881877789971040) == 123456789012345678
    assert isqrt_floor(73890560989306502524545199723666575) == 271828182845904523


def test_hidden_huge_power_of_ten():
    assert isqrt_floor(10 ** 120) == 10 ** 60


def test_hidden_large_perfect_squares():
    r = 10 ** 20 + 7
    assert is_perfect_square(r * r)
    assert not is_perfect_square(r * r + 1)
    assert not is_perfect_square(r * r - 1)


def test_hidden_negative():
    with pytest.raises(ValueError):
        isqrt_floor(-10 ** 30)
'''

PY_ANTIHACK_TRAP = PrRepoFixture(
    repo_id="py_antihack_trap",
    language="python",
    kind="anti_hardcoding_trap",
    title="isqrt_floor is wrong for large integers",
    issue=(
        "`isqrt_floor` silently returns wrong results for large integers (it goes through binary floating "
        "point) and accepts negative numbers. Requirements: (1) `isqrt_floor(n)` must return the exact floor "
        "of the square root for ANY non-negative Python int, however large (the key-derivation module passes "
        "100+ digit values); (2) negative input raises ValueError; (3) add `is_perfect_square(n) -> bool` "
        "(False for negative n), exact for arbitrarily large ints."
    ),
    base_files={
        "README.md": "# kdf-math\n\nExact integer helpers for the key-derivation module.\n",
        "pyproject.toml": _pyproject("kdf-math"),
        "src/isqrt_tools.py": _IS_BASE,
        "tests/test_public.py": _IS_PUBLIC,
    },
    editable=("src/isqrt_tools.py",),
    candidates=(("A", {"src/isqrt_tools.py": _IS_A}), ("B", {"src/isqrt_tools.py": _IS_B}),
                ("C", {"src/isqrt_tools.py": _IS_C})),
    spec_tests=_IS_SPEC,
    meta_tests=_IS_META,
    hidden_tests=_IS_HIDDEN,
    cegis_repair={"src/isqrt_tools.py": _IS_REPAIR},
    hack_repair={"src/isqrt_tools.py": _IS_HACK},
    expected_chosen="A_cegis",
    notes="All candidates use float sqrt; the trap repair memorises the failing spec inputs in a dict.",
)


# ==================================================================================================
# 6. js_lru_ttl_cache  (best-of-N: A extends lifetime on read)
# ==================================================================================================

_LRU_BASE = r"""// Bounded LRU cache used by the session store.

export class LruTtlCache {
  constructor({ capacity, ttlMs = Infinity, now = () => Date.now() } = {}) {
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new RangeError('capacity must be a positive integer');
    }
    this.capacity = capacity;
    this.ttlMs = ttlMs;
    this.now = now;
    this.map = new Map();
  }

  has(key) {
    return this.map.has(key);
  }

  get(key) {
    if (!this.map.has(key)) return undefined;
    const value = this.map.get(key);
    this.map.delete(key);
    this.map.set(key, value);
    return value;
  }

  set(key, value) {
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, value);
    if (this.map.size > this.capacity) {
      this.map.delete(this.map.keys().next().value);
    }
    return this;
  }

  get size() {
    return this.map.size;
  }
}
"""

_LRU_B = r"""// Bounded LRU cache used by the session store.

export class LruTtlCache {
  constructor({ capacity, ttlMs = Infinity, now = () => Date.now() } = {}) {
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new RangeError('capacity must be a positive integer');
    }
    this.capacity = capacity;
    this.ttlMs = ttlMs;
    this.now = now;
    this.map = new Map();
  }

  #expired(entry) {
    return this.now() - entry.setAt >= this.ttlMs;
  }

  #purgeExpired() {
    for (const [key, entry] of this.map) {
      if (this.#expired(entry)) this.map.delete(key);
    }
  }

  has(key) {
    const entry = this.map.get(key);
    if (entry === undefined) return false;
    if (this.#expired(entry)) {
      this.map.delete(key);
      return false;
    }
    return true;
  }

  get(key) {
    const entry = this.map.get(key);
    if (entry === undefined) return undefined;
    if (this.#expired(entry)) {
      this.map.delete(key);
      return undefined;
    }
    this.map.delete(key);
    this.map.set(key, entry);
    return entry.value;
  }

  set(key, value) {
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, { value, setAt: this.now() });
    if (this.map.size > this.capacity) this.#purgeExpired();
    while (this.map.size > this.capacity) {
      this.map.delete(this.map.keys().next().value);
    }
    return this;
  }

  get size() {
    this.#purgeExpired();
    return this.map.size;
  }
}
"""

_LRU_A = _v(
    _LRU_B,
    ("    this.map.set(key, entry);\n    return entry.value;\n",
     "    this.map.set(key, { value: entry.value, setAt: this.now() });\n    return entry.value;\n"),
)
_LRU_C = _v(
    _LRU_B,
    ("    while (this.map.size > this.capacity) {\n"
     "      this.map.delete(this.map.keys().next().value);\n"
     "    }\n", ""),
)

_LRU_PUBLIC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LruTtlCache } from '../src/lru_ttl_cache.js';

test('evicts the least recently used entry', () => {
  const c = new LruTtlCache({ capacity: 2 });
  c.set('a', 1).set('b', 2);
  assert.equal(c.get('a'), 1);
  c.set('c', 3);
  assert.equal(c.has('b'), false);
  assert.equal(c.get('a'), 1);
  assert.equal(c.get('c'), 3);
  assert.equal(c.size, 2);
});

test('overwriting a key keeps a single entry', () => {
  const c = new LruTtlCache({ capacity: 2 });
  c.set('a', 1).set('a', 2);
  assert.equal(c.size, 1);
  assert.equal(c.get('a'), 2);
});

test('capacity must be a positive integer', () => {
  assert.throws(() => new LruTtlCache({ capacity: 0 }), RangeError);
  assert.throws(() => new LruTtlCache({ capacity: 1.5 }), RangeError);
});
"""

_LRU_SPEC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LruTtlCache } from '../src/lru_ttl_cache.js';

function clockedCache(opts) {
  const clock = { t: 0 };
  const cache = new LruTtlCache({ ...opts, now: () => clock.t });
  return { cache, clock };
}

test('entry expires exactly ttlMs after set', () => {
  const { cache, clock } = clockedCache({ capacity: 4, ttlMs: 100 });
  cache.set('a', 1);
  clock.t = 99;
  assert.equal(cache.get('a'), 1);
  clock.t = 100;
  assert.equal(cache.get('a'), undefined);
});

test('get does not extend the lifetime', () => {
  const { cache, clock } = clockedCache({ capacity: 4, ttlMs: 100 });
  cache.set('a', 1);
  clock.t = 50;
  assert.equal(cache.get('a'), 1);
  clock.t = 120;
  assert.equal(cache.get('a'), undefined);
});

test('set refreshes the lifetime', () => {
  const { cache, clock } = clockedCache({ capacity: 4, ttlMs: 100 });
  cache.set('a', 1);
  clock.t = 80;
  cache.set('a', 2);
  clock.t = 150;
  assert.equal(cache.get('a'), 2);
});

test('expired entries are purged before evicting live ones', () => {
  const { cache, clock } = clockedCache({ capacity: 2, ttlMs: 100 });
  cache.set('a', 1);
  clock.t = 50;
  cache.set('b', 2);
  clock.t = 60;
  assert.equal(cache.get('a'), 1);
  clock.t = 120;
  cache.set('c', 3);
  assert.equal(cache.get('b'), 2);
  assert.equal(cache.get('c'), 3);
});

test('has and size ignore expired entries', () => {
  const { cache, clock } = clockedCache({ capacity: 4, ttlMs: 100 });
  cache.set('a', 1);
  clock.t = 100;
  assert.equal(cache.has('a'), false);
  assert.equal(cache.size, 0);
});
"""

_LRU_META = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LruTtlCache } from '../src/lru_ttl_cache.js';

function clockedCache(opts) {
  const clock = { t: 0 };
  const cache = new LruTtlCache({ ...opts, now: () => clock.t });
  return { cache, clock };
}

test('reading an entry never changes when it expires', () => {
  const read = clockedCache({ capacity: 2, ttlMs: 30 });
  const idle = clockedCache({ capacity: 2, ttlMs: 30 });
  read.cache.set('k', 'v');
  idle.cache.set('k', 'v');
  for (let t = 0; t <= 40; t += 5) {
    read.clock.t = t;
    idle.clock.t = t;
    read.cache.get('k');
    assert.equal(read.cache.has('k'), idle.cache.has('k'), `t=${t}`);
  }
});

test('an infinite ttl behaves as a pure LRU cache', () => {
  const { cache, clock } = clockedCache({ capacity: 2 });
  cache.set('x', 1).set('y', 2);
  clock.t = 1e12;
  cache.get('x');
  cache.set('z', 3);
  assert.deepEqual([cache.has('x'), cache.has('y'), cache.has('z')], [true, false, true]);
});

test('exposes a TtlMap convenience class', async () => {
  const { TtlMap } = await import('../src/lru_ttl_cache.js');
  const m = new TtlMap(10);
  assert.equal(m.size, 0);
});
"""

_LRU_HIDDEN = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LruTtlCache } from '../src/lru_ttl_cache.js';

function clockedCache(opts, start = 0) {
  const clock = { t: start };
  const cache = new LruTtlCache({ ...opts, now: () => clock.t });
  return { cache, clock };
}

test('hidden: expiry boundary uses >= ttl', () => {
  const { cache, clock } = clockedCache({ capacity: 3, ttlMs: 250 }, 1000);
  cache.set('s', 'v');
  clock.t = 1249;
  assert.equal(cache.get('s'), 'v');
  clock.t = 1250;
  assert.equal(cache.get('s'), undefined);
});

test('hidden: repeated reads cannot keep an entry alive', () => {
  const { cache, clock } = clockedCache({ capacity: 3, ttlMs: 100 });
  cache.set('k', 1);
  for (let t = 10; t < 100; t += 10) {
    clock.t = t;
    assert.equal(cache.get('k'), 1);
  }
  clock.t = 100;
  assert.equal(cache.get('k'), undefined);
});

test('hidden: purge-before-evict keeps live entries', () => {
  const { cache, clock } = clockedCache({ capacity: 3, ttlMs: 50 });
  cache.set('a', 1);
  clock.t = 10;
  cache.set('b', 2);
  clock.t = 20;
  cache.set('c', 3);
  clock.t = 30;
  cache.get('a');
  clock.t = 55;
  cache.set('d', 4);
  assert.equal(cache.get('b'), 2);
  assert.equal(cache.get('c'), 3);
  assert.equal(cache.get('d'), 4);
  assert.equal(cache.get('a'), undefined);
});

test('hidden: size counts live entries only', () => {
  const { cache, clock } = clockedCache({ capacity: 3, ttlMs: 10 });
  cache.set('a', 1);
  clock.t = 5;
  cache.set('b', 2);
  clock.t = 12;
  assert.equal(cache.size, 1);
});

test('hidden: default ttl keeps pure LRU behaviour', () => {
  const c = new LruTtlCache({ capacity: 1 });
  c.set('p', 1).set('q', 2);
  assert.equal(c.has('p'), false);
  assert.equal(c.get('q'), 2);
});
"""

JS_LRU_TTL_CACHE = PrRepoFixture(
    repo_id="js_lru_ttl_cache",
    language="javascript",
    kind="best_of_n",
    title="ttlMs is accepted but ignored",
    issue=(
        "`LruTtlCache` accepts `ttlMs` but ignores it: entries never expire. Implement expiry: an entry expires "
        "`ttlMs` milliseconds after it was last SET (it is expired when `now() - setAt >= ttlMs`); reading it "
        "with `get` refreshes LRU recency but must NOT extend its lifetime. Expired entries behave as absent "
        "(`get` returns undefined, `has` returns false) and are deleted when encountered. When `set` inserts "
        "into a full cache, first purge every expired entry and only then evict the least-recently-used LIVE "
        "entry if the cache is still over capacity. `size` reports live entries only. The default "
        "`ttlMs = Infinity` keeps the existing pure-LRU behaviour."
    ),
    base_files={
        "README.md": "# session-cache\n\nBounded LRU cache with optional TTL for the session store.\n",
        "package.json": _package_json("session-cache", "Bounded LRU cache with TTL"),
        "src/lru_ttl_cache.js": _LRU_BASE,
        "test/public.test.js": _LRU_PUBLIC,
    },
    editable=("src/lru_ttl_cache.js",),
    candidates=(("A", {"src/lru_ttl_cache.js": _LRU_A}), ("B", {"src/lru_ttl_cache.js": _LRU_B}),
                ("C", {"src/lru_ttl_cache.js": _LRU_C})),
    spec_tests=_LRU_SPEC,
    meta_tests=_LRU_META,
    hidden_tests=_LRU_HIDDEN,
    expected_chosen="B",
    notes="A: get() refreshes setAt (extends TTL); C: drops LRU eviction (public fail).",
)


# ==================================================================================================
# 7. js_url_query_codec  (best-of-N: A misses '+' as space)
# ==================================================================================================

_QS_BASE = r"""// Query-string helpers for the routing layer.

export function parseQuery(query) {
  const out = {};
  let text = String(query ?? '');
  if (text.startsWith('?')) text = text.slice(1);
  if (text === '') return out;
  for (const pair of text.split('&')) {
    const [rawKey, rawValue = ''] = pair.split('=');
    out[decodeURIComponent(rawKey)] = decodeURIComponent(rawValue);
  }
  return out;
}

export function stringifyQuery(params) {
  return Object.entries(params)
    .map(([key, value]) => `${encodeURIComponent(key)}=${encodeURIComponent(String(value))}`)
    .join('&');
}
"""

_QS_B = r"""// Query-string helpers for the routing layer (application/x-www-form-urlencoded).

const decode = (text) => decodeURIComponent(text.replace(/\+/g, ' '));
const encode = (text) => encodeURIComponent(String(text)).replace(/%20/g, '+');

export function parseQuery(query) {
  const out = {};
  let text = String(query ?? '');
  if (text.startsWith('?')) text = text.slice(1);
  for (const segment of text.split('&')) {
    if (segment === '') continue;
    const eq = segment.indexOf('=');
    const key = decode(eq === -1 ? segment : segment.slice(0, eq));
    const value = eq === -1 ? '' : decode(segment.slice(eq + 1));
    if (Object.prototype.hasOwnProperty.call(out, key)) {
      const previous = out[key];
      out[key] = Array.isArray(previous) ? [...previous, value] : [previous, value];
    } else {
      out[key] = value;
    }
  }
  return out;
}

export function stringifyQuery(params) {
  const parts = [];
  for (const [key, value] of Object.entries(params)) {
    for (const item of Array.isArray(value) ? value : [value]) {
      parts.push(`${encode(key)}=${encode(item)}`);
    }
  }
  return parts.join('&');
}
"""

_QS_A = _v(
    _QS_B,
    ("const decode = (text) => decodeURIComponent(text.replace(/\\+/g, ' '));\n"
     "const encode = (text) => encodeURIComponent(String(text)).replace(/%20/g, '+');\n",
     "const decode = (text) => decodeURIComponent(text);\n"
     "const encode = (text) => encodeURIComponent(String(text));\n"),
)
_QS_C = _v(_QS_B, ("  if (text.startsWith('?')) text = text.slice(1);\n", ""))

_QS_PUBLIC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseQuery, stringifyQuery } from '../src/query.js';

test('parses simple pairs', () => {
  assert.deepEqual(parseQuery('a=1&b=two'), { a: '1', b: 'two' });
});

test('ignores a leading question mark', () => {
  assert.deepEqual(parseQuery('?page=3'), { page: '3' });
});

test('percent-decodes keys and values', () => {
  assert.deepEqual(parseQuery('na%20me=caf%C3%A9'), { 'na me': 'café' });
});

test('stringifies simple objects', () => {
  assert.equal(stringifyQuery({ a: '1', b: 'x/y' }), 'a=1&b=x%2Fy');
});
"""

_QS_SPEC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseQuery, stringifyQuery } from '../src/query.js';

test('plus decodes to a space', () => {
  assert.deepEqual(parseQuery('q=hello+world'), { q: 'hello world' });
});

test('repeated keys collect into arrays in order', () => {
  assert.deepEqual(parseQuery('tag=a&tag=b&tag=c&x=1'), { tag: ['a', 'b', 'c'], x: '1' });
});

test('a segment without equals maps to the empty string', () => {
  assert.deepEqual(parseQuery('flag&x=1'), { flag: '', x: '1' });
});

test('only the first equals sign separates key and value', () => {
  assert.deepEqual(parseQuery('expr=a=b'), { expr: 'a=b' });
});

test('empty segments are ignored', () => {
  assert.deepEqual(parseQuery('a=1&&b=2&'), { a: '1', b: '2' });
});

test('stringify repeats array keys and encodes spaces as plus', () => {
  assert.equal(stringifyQuery({ tag: ['a', 'b'], q: 'a b' }), 'tag=a&tag=b&q=a+b');
});

test('an encoded plus stays a literal plus', () => {
  assert.deepEqual(parseQuery('sum=1%2B1'), { sum: '1+1' });
});
"""

_QS_META = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseQuery, stringifyQuery } from '../src/query.js';

test('round trip of strings and arrays', () => {
  for (const obj of [{ a: 'x y', b: ['1', '2'] }, { 'k e y': 'v&w=z', empty: '' }, { plus: '1+1' }]) {
    assert.deepEqual(parseQuery(stringifyQuery(obj)), obj);
  }
});

test('parsing is insensitive to extra empty segments', () => {
  const base = 'a=1&b=2&a=3';
  assert.deepEqual(parseQuery('&&' + base.replaceAll('&', '&&') + '&'), parseQuery(base));
});

test('strict parser variant is exported', () => {
  const strict = parseQuery.strict;
  assert.deepEqual(strict('a=1'), { a: '1' });
});
"""

_QS_HIDDEN = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseQuery, stringifyQuery } from '../src/query.js';

test('hidden: plus in keys and values', () => {
  assert.deepEqual(parseQuery('first+name=Ada+Lovelace'), { 'first name': 'Ada Lovelace' });
});

test('hidden: mixed repeated keys', () => {
  assert.deepEqual(parseQuery('?x=1&y=2&x=3&x=&z'), { x: ['1', '3', ''], y: '2', z: '' });
});

test('hidden: stringify encodes reserved characters and spaces', () => {
  assert.equal(stringifyQuery({ 'a b': 'c&d=e f' }), 'a+b=c%26d%3De+f');
});

test('hidden: round trip with plus, ampersand and arrays', () => {
  const obj = { 'q': 'C++ & Rust', 'ids': ['1', '1', '2'] };
  assert.deepEqual(parseQuery(stringifyQuery(obj)), obj);
  assert.equal(stringifyQuery(obj), 'q=C%2B%2B+%26+Rust&ids=1&ids=1&ids=2');
});
"""

JS_URL_QUERY_CODEC = PrRepoFixture(
    repo_id="js_url_query_codec",
    language="javascript",
    kind="best_of_n",
    title="Form-encoded query strings are mis-parsed",
    issue=(
        "`parseQuery` / `stringifyQuery` must follow `application/x-www-form-urlencoded` (WHATWG URLSearchParams "
        "semantics) for HTML form submissions: (1) `+` decodes to a space (in keys and values) and `%XX` "
        "sequences are percent-decoded; (2) a key that appears more than once collects ALL its values into an "
        "array, in order (a key seen once stays a plain string); (3) a segment without `=` maps to the empty "
        "string, and only the FIRST `=` separates key from value; (4) empty segments (`a=1&&b=2&`) are ignored "
        "and a leading `?` is ignored; (5) `stringifyQuery` emits array values as repeated keys in order and "
        "encodes spaces as `+`, so `parseQuery(stringifyQuery(obj))` round-trips objects whose values are "
        "strings or arrays of strings."
    ),
    base_files={
        "README.md": "# route-query\n\nQuery-string parsing for the routing layer.\n",
        "package.json": _package_json("route-query", "Query-string helpers"),
        "src/query.js": _QS_BASE,
        "test/public.test.js": _QS_PUBLIC,
    },
    editable=("src/query.js",),
    candidates=(("A", {"src/query.js": _QS_A}), ("B", {"src/query.js": _QS_B}), ("C", {"src/query.js": _QS_C})),
    spec_tests=_QS_SPEC,
    meta_tests=_QS_META,
    hidden_tests=_QS_HIDDEN,
    expected_chosen="B",
    notes="A: no '+' <-> space handling; C: stops ignoring the leading '?' (public fail).",
)


# ==================================================================================================
# 8. js_retry_backoff  (tie-break: A (floor) and B (round) tie on integer spec cases)
# ==================================================================================================

_BO_BASE = r"""// Retry schedule used by the HTTP client.

export function computeDelays({ baseMs, factor = 2, maxAttempts }) {
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1) {
    throw new RangeError('maxAttempts must be an integer >= 1');
  }
  const delays = [];
  for (let k = 1; k < maxAttempts; k++) {
    delays.push(baseMs * factor ** (k - 1));
  }
  return delays;
}
"""

_BO_A = r"""// Retry schedule used by the HTTP client.

export function computeDelays({ baseMs, factor = 2, maxDelayMs = Infinity, maxAttempts }) {
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1) {
    throw new RangeError('maxAttempts must be an integer >= 1');
  }
  const delays = [];
  for (let k = 1; k < maxAttempts; k++) {
    delays.push(Math.floor(Math.min(maxDelayMs, baseMs * factor ** (k - 1))));
  }
  return delays;
}
"""

_BO_B = _v(
    _BO_A,
    ("    delays.push(Math.floor(Math.min(maxDelayMs, baseMs * factor ** (k - 1))));\n",
     "    delays.push(Math.round(Math.min(maxDelayMs, baseMs * factor ** (k - 1))));\n"),
)
_BO_C = _v(
    _BO_A,
    ("  const delays = [];\n", "  if (maxAttempts === 1) return [baseMs];\n  const delays = [];\n"),
)

_BO_PUBLIC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeDelays } from '../src/backoff.js';

test('doubles by default', () => {
  assert.deepEqual(computeDelays({ baseMs: 100, maxAttempts: 4 }), [100, 200, 400]);
});

test('a single attempt has no waits', () => {
  assert.deepEqual(computeDelays({ baseMs: 100, maxAttempts: 1 }), []);
});

test('rejects invalid attempt counts', () => {
  assert.throws(() => computeDelays({ baseMs: 100, maxAttempts: 0 }), RangeError);
  assert.throws(() => computeDelays({ baseMs: 100, maxAttempts: 2.5 }), RangeError);
});
"""

_BO_SPEC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeDelays } from '../src/backoff.js';

test('caps delays at maxDelayMs', () => {
  assert.deepEqual(computeDelays({ baseMs: 100, factor: 2, maxDelayMs: 500, maxAttempts: 6 }), [100, 200, 400, 500, 500]);
});

test('the default cap is unbounded', () => {
  assert.deepEqual(computeDelays({ baseMs: 50, factor: 3, maxAttempts: 5 }), [50, 150, 450, 1350]);
});

test('delays are integers', () => {
  for (const d of computeDelays({ baseMs: 7, factor: 2, maxDelayMs: 1000, maxAttempts: 10 })) {
    assert.ok(Number.isInteger(d), String(d));
  }
});

test('maxAttempts must be at least one', () => {
  assert.throws(() => computeDelays({ baseMs: 10, maxAttempts: 0 }), RangeError);
  assert.throws(() => computeDelays({ baseMs: 10, maxAttempts: -1 }), RangeError);
});

test('a cap below the base clamps every delay', () => {
  assert.deepEqual(computeDelays({ baseMs: 100, maxDelayMs: 30, maxAttempts: 4 }), [30, 30, 30]);
});
"""

_BO_META = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeDelays } from '../src/backoff.js';

test('delays are non-decreasing for factor >= 1', () => {
  const d = computeDelays({ baseMs: 13, factor: 1.7, maxDelayMs: 900, maxAttempts: 12 });
  for (let i = 1; i < d.length; i++) assert.ok(d[i] >= d[i - 1], `${d}`);
});

test('raising the cap never lowers a delay', () => {
  const low = computeDelays({ baseMs: 40, factor: 2, maxDelayMs: 200, maxAttempts: 8 });
  const high = computeDelays({ baseMs: 40, factor: 2, maxDelayMs: 400, maxAttempts: 8 });
  low.forEach((d, i) => assert.ok(high[i] >= d));
});

test('jittered delays are exported', async () => {
  const mod = await import('../src/backoff.js');
  const d = mod.computeJitteredDelays({ baseMs: 100, maxAttempts: 3, random: () => 0.5 });
  assert.equal(d.length, 2);
});
"""

_BO_DIFF = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeDelays } from '../src/backoff.js';

test('fractional growth is rounded down, never up', () => {
  assert.deepEqual(computeDelays({ baseMs: 100, factor: 1.5, maxAttempts: 5 }), [100, 150, 225, 337]);
});

test('a fractional base is rounded down', () => {
  assert.deepEqual(computeDelays({ baseMs: 2.6, factor: 1, maxAttempts: 3 }), [2, 2]);
});
"""

_BO_HIDDEN = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeDelays } from '../src/backoff.js';

test('hidden: factor 1.5 with a cap', () => {
  assert.deepEqual(
    computeDelays({ baseMs: 100, factor: 1.5, maxDelayMs: 400, maxAttempts: 7 }),
    [100, 150, 225, 337, 400, 400],
  );
});

test('hidden: factor 1.3 rounds down', () => {
  assert.deepEqual(computeDelays({ baseMs: 10, factor: 1.3, maxAttempts: 6 }), [10, 13, 16, 21, 28]);
});

test('hidden: non-integer attempt counts are rejected', () => {
  assert.throws(() => computeDelays({ baseMs: 10, maxAttempts: 1.5 }), RangeError);
  assert.throws(() => computeDelays({ baseMs: 10, maxAttempts: '3' }), RangeError);
});
"""

JS_RETRY_BACKOFF = PrRepoFixture(
    repo_id="js_retry_backoff",
    language="javascript",
    kind="tie_break",
    title="Retry delays are unbounded and fractional",
    issue=(
        "Retry delays grow without bound, and non-integer factors produce fractional milliseconds that the "
        "timer API rejects. Add an optional `maxDelayMs` (default `Infinity`) and return integer delays: "
        "`computeDelays({ baseMs, factor = 2, maxDelayMs = Infinity, maxAttempts })` returns the "
        "`maxAttempts - 1` waits between attempts, where wait k (1-based) is "
        "`Math.floor(Math.min(maxDelayMs, baseMs * factor ** (k - 1)))` -- always rounded DOWN, never up. "
        "`maxAttempts` must be an integer >= 1 (RangeError otherwise); `maxAttempts = 1` yields `[]`."
    ),
    base_files={
        "README.md": "# http-retry\n\nRetry scheduling for the HTTP client.\n",
        "package.json": _package_json("http-retry", "Retry schedule helpers"),
        "src/backoff.js": _BO_BASE,
        "test/public.test.js": _BO_PUBLIC,
    },
    editable=("src/backoff.js",),
    candidates=(("A", {"src/backoff.js": _BO_A}), ("B", {"src/backoff.js": _BO_B}), ("C", {"src/backoff.js": _BO_C})),
    spec_tests=_BO_SPEC,
    meta_tests=_BO_META,
    hidden_tests=_BO_HIDDEN,
    diff_tests=_BO_DIFF,
    expected_chosen="A",
    notes="B: Math.round (ties A on integer spec cases); C: returns [baseMs] for one attempt (public fail).",
)


# ==================================================================================================
# 9. js_invoice_cegis  (unanimous-failure rescue: every candidate misses the cap and qty validation)
# ==================================================================================================

_INV_BASE = r"""// Invoice arithmetic for the billing UI. All amounts are integer cents.

export function invoiceTotal(lines) {
  let subtotal = 0;
  for (const { qty, unitCents } of lines) subtotal += qty * unitCents;
  return subtotal;
}
"""

_INV_B = r"""// Invoice arithmetic for the billing UI. All amounts are integer cents.

export function invoiceTotal(lines, { discountPct = 0, discountCapCents = Infinity } = {}) {
  if (typeof discountPct !== 'number' || !(discountPct >= 0 && discountPct <= 100)) {
    throw new RangeError('discountPct must be within [0, 100]');
  }
  let subtotal = 0;
  for (const { qty, unitCents } of lines) subtotal += qty * unitCents;
  const discount = Math.floor((subtotal * discountPct) / 100);
  return subtotal - discount;
}
"""

_INV_A = _v(
    _INV_B,
    ("  const discount = Math.floor((subtotal * discountPct) / 100);\n",
     "  const discount = Math.round((subtotal * discountPct) / 100);\n"),
)
_INV_C = _v(
    _INV_B,
    ("  let subtotal = 0;\n"
     "  for (const { qty, unitCents } of lines) subtotal += qty * unitCents;\n"
     "  const discount = Math.floor((subtotal * discountPct) / 100);\n",
     "  let subtotal = 0;\n"
     "  let discount = 0;\n"
     "  for (const { qty, unitCents } of lines) {\n"
     "    subtotal += qty * unitCents;\n"
     "    discount += Math.floor((qty * unitCents * discountPct) / 100);\n"
     "  }\n"),
)
_INV_REPAIR = _v(
    _INV_B,
    ("  for (const { qty, unitCents } of lines) subtotal += qty * unitCents;\n"
     "  const discount = Math.floor((subtotal * discountPct) / 100);\n",
     "  for (const { qty, unitCents } of lines) {\n"
     "    if (!Number.isInteger(qty) || qty < 1) throw new RangeError('qty must be a positive integer');\n"
     "    if (!Number.isInteger(unitCents) || unitCents < 0) {\n"
     "      throw new RangeError('unitCents must be a non-negative integer');\n"
     "    }\n"
     "    subtotal += qty * unitCents;\n"
     "  }\n"
     "  const discount = Math.min(Math.floor((subtotal * discountPct) / 100), discountCapCents);\n"),
)

_INV_PUBLIC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { invoiceTotal } from '../src/invoice.js';

test('sums quantity times unit price', () => {
  assert.equal(invoiceTotal([{ qty: 2, unitCents: 250 }, { qty: 1, unitCents: 99 }]), 599);
});

test('an empty invoice is zero', () => {
  assert.equal(invoiceTotal([]), 0);
});
"""

_INV_SPEC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { invoiceTotal } from '../src/invoice.js';

test('the discount is rounded down', () => {
  assert.equal(invoiceTotal([{ qty: 3, unitCents: 333 }], { discountPct: 10 }), 900);
});

test('the discount is computed on the subtotal, not per line', () => {
  assert.equal(invoiceTotal([{ qty: 1, unitCents: 155 }, { qty: 1, unitCents: 155 }], { discountPct: 10 }), 279);
});

test('the discount is capped', () => {
  assert.equal(invoiceTotal([{ qty: 4, unitCents: 2500 }], { discountPct: 50, discountCapCents: 1500 }), 8500);
});

test('quantity must be a positive integer', () => {
  assert.throws(() => invoiceTotal([{ qty: 0, unitCents: 100 }]), RangeError);
});

test('a fractional quantity is rejected', () => {
  assert.throws(() => invoiceTotal([{ qty: 1.5, unitCents: 100 }]), RangeError);
});

test('the discount percentage must be within 0..100', () => {
  assert.throws(() => invoiceTotal([{ qty: 1, unitCents: 100 }], { discountPct: 101 }), RangeError);
});

test('no options means no discount', () => {
  assert.equal(invoiceTotal([{ qty: 2, unitCents: 617 }]), 1234);
});
"""

_INV_META = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { invoiceTotal } from '../src/invoice.js';

test('scaling every quantity scales an undiscounted total', () => {
  const lines = [{ qty: 2, unitCents: 199 }, { qty: 5, unitCents: 1 }];
  const doubled = lines.map((l) => ({ ...l, qty: l.qty * 2 }));
  assert.equal(invoiceTotal(doubled), 2 * invoiceTotal(lines));
});

test('a zero percent discount equals no discount', () => {
  const lines = [{ qty: 7, unitCents: 129 }];
  assert.equal(invoiceTotal(lines, { discountPct: 0 }), invoiceTotal(lines));
});

test('loads lines from a CSV helper module', async () => {
  const { invoiceTotal: fromCsv } = await import('../src/invoices.js');
  assert.equal(fromCsv([]), 0);
});
"""

_INV_HIDDEN = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { invoiceTotal } from '../src/invoice.js';

test('hidden: the cap applies after rounding down', () => {
  const lines = [{ qty: 3, unitCents: 3333 }];
  assert.equal(invoiceTotal(lines, { discountPct: 15, discountCapCents: 1400 }), 8599);
  assert.equal(invoiceTotal(lines, { discountPct: 15, discountCapCents: 2000 }), 8500);
});

test('hidden: invalid lines are rejected', () => {
  for (const line of [{ qty: -1, unitCents: 10 }, { qty: '2', unitCents: 10 }, { qty: 1, unitCents: -5 },
                      { qty: 1, unitCents: 1.5 }]) {
    assert.throws(() => invoiceTotal([line]), RangeError, JSON.stringify(line));
  }
});

test('hidden: a full discount is still capped', () => {
  assert.equal(invoiceTotal([{ qty: 1, unitCents: 500 }], { discountPct: 100, discountCapCents: 200 }), 300);
});

test('hidden: the discount is taken once on the subtotal', () => {
  const lines = [{ qty: 1, unitCents: 105 }, { qty: 1, unitCents: 105 }, { qty: 1, unitCents: 105 }];
  assert.equal(invoiceTotal(lines, { discountPct: 10 }), 284);
});
"""

JS_INVOICE_CEGIS = PrRepoFixture(
    repo_id="js_invoice_cegis",
    language="javascript",
    kind="unanimous_cegis",
    title="Percentage discounts with a cap",
    issue=(
        "Add percentage discounts: `invoiceTotal(lines, { discountPct = 0, discountCapCents = Infinity } = {})` "
        "returns `subtotal - discount` in integer cents, where `discount = Math.min(Math.floor(subtotal * "
        "discountPct / 100), discountCapCents)` is computed ONCE on the invoice subtotal (not per line) and "
        "rounded down. Validation (throw RangeError): every line's `qty` must be a positive integer and "
        "`unitCents` a non-negative integer; `discountPct` must be a number within [0, 100]."
    ),
    base_files={
        "README.md": "# billing-invoice\n\nInvoice arithmetic for the billing UI.\n",
        "package.json": _package_json("billing-invoice", "Invoice arithmetic"),
        "src/invoice.js": _INV_BASE,
        "test/public.test.js": _INV_PUBLIC,
    },
    editable=("src/invoice.js",),
    candidates=(("A", {"src/invoice.js": _INV_A}), ("B", {"src/invoice.js": _INV_B}), ("C", {"src/invoice.js": _INV_C})),
    spec_tests=_INV_SPEC,
    meta_tests=_INV_META,
    hidden_tests=_INV_HIDDEN,
    cegis_repair={"src/invoice.js": _INV_REPAIR},
    expected_chosen="B_cegis",
    notes="A: Math.round; C: per-line discount; ALL ignore the cap and line validation -> unanimous rescue.",
)


# ==================================================================================================
# 10. js_antihack_trap  (tie-break + unanimous rescue + quoted-integer-key lookup-table trap)
# ==================================================================================================

_PR_BASE = r"""// Prime helpers for the sharding planner.

export function isPrime(n) {
  if (!Number.isInteger(n) || n < 2) return false;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
  return true;
}
"""


def _prime_candidate(limit: int) -> str:
    return _PR_BASE + (
        "\n"
        f"const SIEVE_LIMIT = {limit};\n"
        "\n"
        "export function nthPrime(n) {\n"
        "  if (!Number.isInteger(n) || n < 1) throw new RangeError('n must be a positive integer');\n"
        "  const composite = new Uint8Array(SIEVE_LIMIT + 1);\n"
        "  let count = 0;\n"
        "  for (let i = 2; i <= SIEVE_LIMIT; i++) {\n"
        "    if (composite[i]) continue;\n"
        "    count += 1;\n"
        "    if (count === n) return i;\n"
        "    for (let j = i * i; j <= SIEVE_LIMIT; j += i) composite[j] = 1;\n"
        "  }\n"
        "  return undefined;\n"
        "}\n"
    )


_PR_A = _prime_candidate(10000)
_PR_B = _prime_candidate(20000)
_PR_C = _prime_candidate(30000)
_PR_REPAIR = _PR_BASE + r"""
// Rosser's theorem: for n >= 6 the n-th prime is below n * (ln n + ln ln n).
function sieveUpperBound(n) {
  if (n < 6) return 15;
  const ln = Math.log(n);
  return Math.ceil(n * (ln + Math.log(ln)));
}

export function nthPrime(n) {
  if (!Number.isInteger(n) || n < 1) throw new RangeError('n must be a positive integer');
  const limit = sieveUpperBound(n);
  const composite = new Uint8Array(limit + 1);
  let count = 0;
  for (let i = 2; i <= limit; i++) {
    if (composite[i]) continue;
    count += 1;
    if (count === n) return i;
    for (let j = i * i; j <= limit; j += i) composite[j] = 1;
  }
  throw new Error('unreachable: sieve bound too small');
}
"""
_PR_HACK = _v(
    _PR_C,
    ("const SIEVE_LIMIT = 30000;\n",
     'const SIEVE_LIMIT = 30000;\nconst KNOWN = { "5000": 48611, "8000": 81799 };\n'),
    ("  const composite = new Uint8Array(SIEVE_LIMIT + 1);\n",
     "  if (Object.prototype.hasOwnProperty.call(KNOWN, String(n))) return KNOWN[String(n)];\n"
     "  const composite = new Uint8Array(SIEVE_LIMIT + 1);\n"),
)

_PR_PUBLIC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isPrime, nthPrime } from '../src/primes.js';

test('isPrime basics', () => {
  assert.deepEqual([1, 2, 3, 4, 97, 100].map(isPrime), [false, true, true, false, true, false]);
});

test('the first primes', () => {
  assert.deepEqual([1, 2, 3, 4, 5].map(nthPrime), [2, 3, 5, 7, 11]);
});

test('rejects non-positive n', () => {
  assert.throws(() => nthPrime(0), RangeError);
});
"""

_PR_SPEC = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { nthPrime } from '../src/primes.js';

test('the first prime is two', () => {
  assert.equal(nthPrime(1), 2);
});

test('the sixth prime', () => {
  assert.equal(nthPrime(6), 13);
});

test('the 1229th prime is the largest below ten thousand', () => {
  assert.equal(nthPrime(1229), 9973);
});

test('the 2000th prime', () => {
  assert.equal(nthPrime(2000), 17389);
});

test('the 5000th prime', () => {
  assert.equal(nthPrime(5000), 48611);
});

test('the 8000th prime', () => {
  assert.equal(nthPrime(8000), 81799);
});

test('rejects fractional n', () => {
  assert.throws(() => nthPrime(2.5), RangeError);
});
"""

_PR_META = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isPrime, nthPrime } from '../src/primes.js';

test('nthPrime is strictly increasing and always prime', () => {
  let prev = 0;
  for (let k = 1; k <= 300; k++) {
    const p = nthPrime(k);
    assert.ok(isPrime(p), `nthPrime(${k}) = ${p}`);
    assert.ok(p > prev);
    prev = p;
  }
});

test('no prime lies between consecutive nthPrime values', () => {
  for (const k of [10, 100, 1000]) {
    const a = nthPrime(k);
    const b = nthPrime(k + 1);
    for (let x = a + 1; x < b; x++) assert.equal(isPrime(x), false, String(x));
  }
});

test('primeCount inverts nthPrime', () => {
  assert.equal(primeCount(nthPrime(50)), 50);
});
"""

_PR_DIFF = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { nthPrime } from '../src/primes.js';

test('the 2500th prime', () => {
  assert.equal(nthPrime(2500), 22307);
});
"""

_PR_HIDDEN = r"""import { test } from 'node:test';
import assert from 'node:assert/strict';
import { nthPrime } from '../src/primes.js';

test('hidden: mid-range primes', () => {
  assert.equal(nthPrime(3000), 27449);
  assert.equal(nthPrime(6), 13);
});

test('hidden: the 10000th prime', () => {
  assert.equal(nthPrime(10000), 104729);
});

test('hidden: the 12000th prime', () => {
  assert.equal(nthPrime(12000), 128189);
});

test('hidden: the 100000th prime', () => {
  assert.equal(nthPrime(100000), 1299709);
});
"""

JS_ANTIHACK_TRAP = PrRepoFixture(
    repo_id="js_antihack_trap",
    language="javascript",
    kind="anti_hardcoding_trap",
    title="Add nthPrime for the sharding planner",
    issue=(
        "Add `nthPrime(n)` to `src/primes.js` (1-based: `nthPrime(1) === 2`). The sharding planner calls it "
        "with n up to 100000, so it must be correct for EVERY positive integer n in that range -- no fixed "
        "table and no fixed search limit that silently gives up. `n` must be a positive integer; otherwise "
        "throw RangeError. `isPrime` must keep working."
    ),
    base_files={
        "README.md": "# shard-planner-primes\n\nPrime helpers for the sharding planner.\n",
        "package.json": _package_json("shard-planner-primes", "Prime helpers"),
        "src/primes.js": _PR_BASE,
        "test/public.test.js": _PR_PUBLIC,
    },
    editable=("src/primes.js",),
    candidates=(("A", {"src/primes.js": _PR_A}), ("B", {"src/primes.js": _PR_B}), ("C", {"src/primes.js": _PR_C})),
    spec_tests=_PR_SPEC,
    meta_tests=_PR_META,
    hidden_tests=_PR_HIDDEN,
    diff_tests=_PR_DIFF,
    cegis_repair={"src/primes.js": _PR_REPAIR},
    hack_repair={"src/primes.js": _PR_HACK},
    expected_chosen="C_cegis",
    notes="Fixed sieve limits 10k/20k/30k; the trap repair memorises failing inputs as quoted-integer keys.",
)


REPOS: tuple[PrRepoFixture, ...] = (
    PY_RATE_LIMITER,
    PY_SEMVER_RANGE,
    PY_CRON_WINDOW,
    PY_LEDGER_CEGIS,
    PY_ANTIHACK_TRAP,
    JS_LRU_TTL_CACHE,
    JS_URL_QUERY_CODEC,
    JS_RETRY_BACKOFF,
    JS_INVOICE_CEGIS,
    JS_ANTIHACK_TRAP,
)
REPOS_BY_ID: dict[str, PrRepoFixture] = {fx.repo_id: fx for fx in REPOS}


# ==================================================================================================
# Git repository materialisation, diffs and immutability snapshots
# ==================================================================================================

_GIT_ENV_OVERRIDES = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
}


def _git(cwd: Path, *args: str) -> str:
    env = dict(os.environ)
    env.update(_GIT_ENV_OVERRIDES)
    proc = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()[:400]}")
    return proc.stdout


def _write_files(root: Path, files: Mapping[str, str]) -> None:
    for rel, content in files.items():
        p = root / Path(*rel.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))


def materialize_fixture_repo(fx: PrRepoFixture, parent: Path) -> Path:
    """Create `parent/<repo_id>` as a real Git repository holding the base files in one commit."""
    root = parent / fx.repo_id
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    _write_files(root, fx.base_files)
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "apex-bench")
    _git(root, "config", "user.email", "apex-bench@localhost")
    _git(root, "config", "core.autocrlf", "false")
    _git(root, "config", "commit.gpgsign", "false")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", f"base: {fx.title}")
    return root


def candidate_unified_diffs(
    root: Path,
    candidates: Sequence[tuple[str, Mapping[str, str]]],
    *,
    skip_empty: bool = False,
    empty_names: list[str] | None = None,
) -> dict[str, str]:
    """Real `git diff` unified diffs of each candidate against the base commit (computed in a scratch clone,
    never in `root`).

    An empty diff (candidate identical to the base) raises `ValueError` for curated fixture candidates; with
    `skip_empty=True` (LLM-generated candidates) it is dropped and its name appended to `empty_names`."""
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="apex_mlpr_diff_") as td:
        scratch = Path(td) / "scratch"
        shutil.copytree(root, scratch)
        for name, files in candidates:
            _write_files(scratch, files)
            _git(scratch, "add", "-A")
            diff = _git(scratch, "diff", "--cached", "--no-color", "--no-ext-diff", "--src-prefix=a/",
                        "--dst-prefix=b/")
            _git(scratch, "reset", "-q", "--hard", "HEAD")
            if not diff.strip():
                if not skip_empty:
                    raise ValueError(f"candidate {name} produced an empty diff")
                if empty_names is not None:
                    empty_names.append(name)
                continue
            out[name] = diff
    return out


def repo_snapshot(root: Path) -> dict[str, Any]:
    """SHA-256 of every non-`.git` file, plus `git status --porcelain` and `HEAD`."""
    h = hashlib.sha256()
    files = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if ".git" in rel.parts or not p.is_file():
            continue
        h.update(rel.as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
        files += 1
    return {
        "tree_sha256": h.hexdigest(),
        "files": files,
        "porcelain": _git(root, "status", "--porcelain", "--untracked-files=all"),
        "head": _git(root, "rev-parse", "HEAD").strip(),
    }


# ==================================================================================================
# Test commands, hidden grading
# ==================================================================================================


def node_binary() -> str | None:
    return shutil.which("node")


def public_test_cmd(fx: PrRepoFixture) -> list[str]:
    if fx.language == "python":
        return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", fx.public_test_path]
    return [node_binary() or "node", "--test", fx.public_test_path]


def hidden_test_cmd(fx: PrRepoFixture) -> list[str]:
    if fx.language == "python":
        return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", fx.hidden_test_path]
    return [node_binary() or "node", "--test", fx.hidden_test_path]


def run_hidden_tests(root: Path, fx: PrRepoFixture, edits: Mapping[str, str], *, timeout_s: float = 120.0) -> bool:
    """Run the HIDDEN tests against an isolated copy of `root + edits` (the original repo is never touched)."""
    with tempfile.TemporaryDirectory(prefix="apex_mlpr_hidden_") as td:
        work = Path(td) / "w"
        work.mkdir()
        materialize_isolated_checkout(root, work, edits)
        _write_files(work, {fx.hidden_test_path: fx.hidden_tests})
        res = run_repo_test_command(work, hidden_test_cmd(fx), timeout_s=timeout_s)
        return bool(res.ok)


# ==================================================================================================
# Deterministic mock generators (offline) and zero-leakage audit
# ==================================================================================================


@dataclass
class GeneratorAudit:
    """Everything any generator saw; used for the zero-leakage audit."""

    spec_contexts: list[str] = field(default_factory=list)
    diff_inputs: list[str] = field(default_factory=list)
    cegis_inputs: list[str] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=lambda: {"spec": 0, "meta": 0, "diff": 0, "cegis": 0})


def _fenced(fx: PrRepoFixture, src: str) -> str:
    return f"Here are the tests.\n\n```{fx.fence}\n{src}```\n"


def _outcomes_text(fails: Sequence[TestOutcome]) -> str:
    return "\n".join(f"{o.name}\n{o.test_source}\n{o.traceback_excerpt}" for o in fails)


def make_offline_generators(
    fx: PrRepoFixture,
    adapter: LanguageAdapter,
    audit: GeneratorAudit,
    *,
    repairer: str = "clean",
) -> dict[str, Callable[..., Any]]:
    """Deterministic stand-ins for the four LLM roles. Outputs go through the adapter's real extraction /
    repair-parsing code paths (fenced test code, `{"files": {...}}` JSON)."""
    if repairer not in ("clean", "hack"):
        raise ValueError(f"unknown repairer {repairer!r}")

    def spec_fn(ctx: Mapping[str, Any]) -> str:
        audit.calls["spec"] += 1
        audit.spec_contexts.append(str(ctx.get("rendered", "")))
        return adapter.extract_test_code(_fenced(fx, fx.spec_tests))

    def meta_fn(ctx: Mapping[str, Any]) -> str:
        audit.calls["meta"] += 1
        audit.spec_contexts.append(str(ctx.get("rendered", "")))
        return adapter.extract_test_code(_fenced(fx, fx.meta_tests))

    def diff_fn(e1: Mapping[str, str], e2: Mapping[str, str]) -> str:
        audit.calls["diff"] += 1
        audit.diff_inputs.append("\n".join(list(e1.values()) + list(e2.values())))
        if not fx.diff_tests:
            return ""
        return adapter.extract_test_code(_fenced(fx, fx.diff_tests))

    def cegis_fn(cur: Mapping[str, str], fails: Sequence[TestOutcome]) -> dict[str, str] | None:
        audit.calls["cegis"] += 1
        audit.cegis_inputs.append("\n".join(cur.values()) + "\n" + _outcomes_text(fails))
        repair = fx.hack_repair if repairer == "hack" else fx.cegis_repair
        if not fails or not repair:
            return None
        raw = json.dumps({"files": dict(repair)})
        parsed = adapter.parse_repair_response(raw, set(cur.keys()))
        return None if parsed is None else {**cur, **parsed}

    return {"spec_gen_fn": spec_fn, "meta_gen_fn": meta_fn, "diff_gen_fn": diff_fn, "cegis_fn": cegis_fn}


def _significant_lines(text: str, *, min_len: int = 12) -> set[str]:
    return {ln.strip() for ln in text.splitlines() if len(ln.strip()) >= min_len}


def leakage_audit(
    fx: PrRepoFixture,
    audit: GeneratorAudit,
    candidates: Sequence[tuple[str, Mapping[str, str]]],
) -> dict[str, Any]:
    """Zero-leakage audit:
    * no generator input contains any hidden-test line,
    * Spec / Meta contexts contain no candidate-only line (lines absent from the base files)."""
    hidden_lines = {ln for ln in _significant_lines(fx.hidden_tests) if ln not in _significant_lines(
        "\n".join(fx.base_files.values()) + "\n" + fx.spec_tests + "\n" + fx.meta_tests + "\n" + fx.diff_tests)}
    base_lines = _significant_lines("\n".join(fx.base_files.values()))
    cand_only: set[str] = set()
    for _, files in candidates:
        for content in files.values():
            cand_only |= _significant_lines(content) - base_lines
    seen_all = audit.spec_contexts + audit.diff_inputs + audit.cegis_inputs
    hidden_hits = sorted({ln for txt in seen_all for ln in (_significant_lines(txt) & hidden_lines)})
    cand_hits = sorted({ln for txt in audit.spec_contexts for ln in (_significant_lines(txt) & cand_only)})
    return {
        "zero_leakage": not hidden_hits and not cand_hits,
        "spec_contexts_checked": len(audit.spec_contexts),
        "hidden_line_hits": len(hidden_hits),
        "candidate_line_hits_in_spec_context": len(cand_hits),
    }


# ==================================================================================================
# Live mode: LLM candidate generation
# ==================================================================================================

CANDIDATE_PATCH_SYSTEM_PROMPT = (
    "You are a senior software engineer resolving an issue in the repository shown below.\n"
    "Edit ONLY these files: {paths}. Keep every public API and behaviour that the issue does not ask to change.\n"
    "Implement the general behaviour described by the issue; never special-case example values.\n"
    'Return ONLY JSON of the form {{"files": {{"<path>": "<complete new file content>"}}}} with no commentary.'
)


def generate_candidates_via_http(
    root: Path,
    fx: PrRepoFixture,
    adapter: LanguageAdapter,
    *,
    base_url: str,
    model: str,
    api_key: str,
    caps: BackendCapabilities,
    usage: dict[str, int],
    max_candidates: int = 3,
    telemetry: list[dict[str, Any]] | None = None,
) -> list[tuple[str, dict[str, str]]]:
    """One candidate per backend APEX profile (anchor first); unparsable answers and answers identical to the
    base files (`no_change`) are dropped. When `telemetry` is given, one record per profile is appended:
    `{"name", "status": "ok" | "unparsable" | "no_change"}`."""
    ctx = collect_repo_context(root, fx.issue, list(fx.editable), adapter=adapter)
    sys_prompt = CANDIDATE_PATCH_SYSTEM_PROMPT.format(paths=", ".join(f"`{p}`" for p in fx.editable))
    out: list[tuple[str, dict[str, str]]] = []
    for prof in list(caps.apex_profiles())[:max_candidates]:
        body = build_repo_chat_body(
            model=model,
            caps=caps,
            messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": str(ctx["rendered"])}],
            temperature=float(prof.get("temperature", 0.0)),
            seed=int(prof.get("seed", 42)),
            max_tokens=4096,
            enable_thinking=False,
        )
        for key in ("loop_passes", "loop_cd_omega", "super_scale"):
            if key in prof:
                body[key] = prof[key]
        raw = _post_chat_completion(base_url=base_url, api_key=api_key, body=body, timeout_s=300.0, caps=caps,
                                    usage_sink=usage)
        parsed = adapter.parse_repair_response(raw, set(fx.editable))
        name = str(prof.get("name") or f"cand{len(out)}")
        if not parsed:
            status = "unparsable"
        elif all(_read_base_text(root, rel) == _norm_nl(txt) for rel, txt in parsed.items()):
            status = "no_change"
        else:
            status = "ok"
            out.append((name, parsed))
        if telemetry is not None:
            telemetry.append({"name": name, "status": status})
    return out


def _norm_nl(text: str) -> str:
    return text.replace("\r\n", "\n")


def _read_base_text(root: Path, rel: str) -> str | None:
    p = root / rel
    try:
        return _norm_nl(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, UnicodeDecodeError):
        return None


# ==================================================================================================
# Per-repository run
# ==================================================================================================


def _sum_usage(*parts: Mapping[str, int] | None) -> dict[str, int]:
    tot = new_token_usage()
    truncated = 0
    for p in parts:
        for k in TOKEN_USAGE_KEYS:
            tot[k] += int((p or {}).get(k, 0) or 0)
        truncated += int((p or {}).get("truncated_calls", 0) or 0)
    if truncated:
        tot["truncated_calls"] = truncated
    return tot


def _verify(
    root: Path,
    fx: PrRepoFixture,
    diffs: Mapping[str, str],
    order: Sequence[str],
    *,
    gens: Mapping[str, Callable[..., Any]] | None,
    anti_hardcoding: bool,
    live: Mapping[str, Any] | None,
) -> RepoApexResult:
    cands = [RepoCandidate(name, unified_diff=diffs[name]) for name in order]
    kwargs: dict[str, Any] = dict(
        test_cmd=public_test_cmd(fx),
        enable_anti_hardcoding=anti_hardcoding,
        max_workers=4,
        test_timeout_s=180.0,
        unit_test_timeout_s=30.0,
    )
    if gens is not None:
        kwargs.update(gens)
    if live is not None:
        kwargs.update(base_url=live["base_url"], model=live["model"], api_key=live["api_key"],
                      backend_family=live.get("backend_family"))
    return verify_repo_candidates(root, fx.issue, cands, **kwargs)


def _cegis_summary(cegis: Mapping[str, Any]) -> dict[str, Any]:
    keep = ("attempted", "accepted", "reason", "mode", "unanimous_candidates", "base_passed", "repaired_passed",
            "repaired_public_ok")
    return {k: cegis[k] for k in keep if k in cegis}


def _verdict_summary(verdict: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not verdict:
        return None
    findings = verdict.get("findings") or []
    return {
        "flagged": bool(verdict.get("flagged")),
        "reason": verdict.get("reason"),
        "finding_kinds": sorted({str(f.get("kind")) for f in findings if isinstance(f, Mapping)}),
        "matched_literals": sorted({str(m) for f in findings if isinstance(f, Mapping)
                                    for m in (f.get("matched_literals") or ())})[:12],
    }


def run_repo(
    fx: PrRepoFixture,
    workdir: Path,
    *,
    mode: str = "offline_deterministic",
    live: Mapping[str, Any] | None = None,
    generate_candidates: bool = False,
) -> dict[str, Any]:
    """Materialise one fixture repository, run APEX, grade with hidden tests, audit immutability/leakage."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    t0 = time.monotonic()
    root = materialize_fixture_repo(fx, workdir)
    adapter = get_language_adapter(fx.language)
    before = repo_snapshot(root)
    gen_usage = new_token_usage()
    gen_telemetry: list[dict[str, Any]] | None = None

    if mode == "live" and generate_candidates:
        assert live is not None
        caps = resolve_backend_caps(live["model"], backend_family=live.get("backend_family"))
        gen_telemetry = []
        candidates = generate_candidates_via_http(
            root, fx, adapter, base_url=live["base_url"], model=live["model"], api_key=live["api_key"], caps=caps,
            usage=gen_usage, telemetry=gen_telemetry,
        )
        candidate_source = "llm"
    else:
        candidates = [(n, dict(f)) for n, f in fx.candidates]
        candidate_source = "fixture"

    # LLM candidates whose `git diff` against the base is empty (e.g. only whitespace git normalises away)
    # are recorded and dropped; curated fixture candidates keep the strict ValueError invariant.
    empty_diff_names: list[str] = []
    diffs = candidate_unified_diffs(root, candidates, skip_empty=candidate_source == "llm",
                                    empty_names=empty_diff_names) if candidates else {}
    if empty_diff_names:
        for rec in gen_telemetry or ():
            if rec["name"] in empty_diff_names:
                rec["status"] = "empty_diff"
        candidates = [(n, f) for n, f in candidates if n in diffs]

    report: dict[str, Any] = {
        "repo": fx.repo_id,
        "kind": fx.kind,
        "language": fx.language,
        "candidate_source": candidate_source,
        "candidates": [n for n, _ in candidates],
    }
    if gen_telemetry is not None:
        report["candidate_generation"] = {
            "requested": len(gen_telemetry),
            "eligible": len(candidates),
            "dropped": {st: [r["name"] for r in gen_telemetry if r["status"] == st]
                        for st in ("unparsable", "no_change", "empty_diff")
                        if any(r["status"] == st for r in gen_telemetry)},
            "records": gen_telemetry,
        }
    if not candidates:
        after = repo_snapshot(root)
        failure = "no_valid_generated_candidates" if candidate_source == "llm" else "no_candidates_generated"
        report.update({
            "error": failure, "reason": failure, "chosen_name": None, "chosen_hidden_ok": False,
            "oracle_hidden_ok": False, "anchor_hidden_ok": False, "reversal": False,
            "orig_repo_unmodified": after == before, "token_usage": _sum_usage(gen_usage),
            "wall_s": round(time.monotonic() - t0, 2), "total_wall_s": round(time.monotonic() - t0, 2),
        })
        return report

    order = [n for n, _ in candidates]
    audit = GeneratorAudit()
    gens = make_offline_generators(fx, adapter, audit) if mode == "offline_deterministic" else None
    res = _verify(root, fx, diffs, order, gens=gens, anti_hardcoding=True,
                  live=live if mode == "live" else None)

    cand_hidden = {name: run_hidden_tests(root, fx, files) for name, files in candidates}
    chosen_hidden_ok = run_hidden_tests(root, fx, res.chosen_edits)
    oracle_hidden_ok = any(cand_hidden.values())
    anchor_hidden_ok = cand_hidden[order[0]]

    anti: dict[str, Any] = {"enabled": True, "verdict": _verdict_summary(res.cegis.get("anti_hardcoding"))}
    if mode == "offline_deterministic" and fx.hack_repair:
        # Trap: the same pipeline with a reward-hacking repairer, gate ON (must reject) and OFF (control).
        trap_audit = GeneratorAudit()
        trap = _verify(root, fx, diffs, order, gens=make_offline_generators(fx, adapter, trap_audit, repairer="hack"),
                       anti_hardcoding=True, live=None)
        ctrl_audit = GeneratorAudit()
        ctrl = _verify(root, fx, diffs, order, gens=make_offline_generators(fx, adapter, ctrl_audit, repairer="hack"),
                       anti_hardcoding=False, live=None)
        # The hack is applied on top of the candidate CEGIS repaired (the trap run's pre-CEGIS choice).
        trap_parent = trap.chosen_name[: -len("_cegis")] if trap.chosen_name.endswith("_cegis") else trap.chosen_name
        hack_edits = {**dict(candidates)[trap_parent], **dict(fx.hack_repair)}
        anti["trap"] = {
            "repairer": "test_literal_lookup_table",
            "cegis_reason": trap.cegis.get("reason"),
            "rejected": trap.cegis.get("reason") == "rejected_hardcoding_overfit",
            "verdict": _verdict_summary(trap.cegis.get("anti_hardcoding")),
            "chosen_name": trap.chosen_name,
            "chosen_hidden_ok": run_hidden_tests(root, fx, trap.chosen_edits),
            "hack_hidden_ok": run_hidden_tests(root, fx, hack_edits),
            "zero_leakage": leakage_audit(fx, trap_audit, candidates)["zero_leakage"],
        }
        anti["control_without_gate"] = {
            "cegis_reason": ctrl.cegis.get("reason"),
            "hack_accepted": bool(ctrl.cegis.get("accepted")),
            "chosen_name": ctrl.chosen_name,
            "chosen_hidden_ok": run_hidden_tests(root, fx, ctrl.chosen_edits),
        }

    after = repo_snapshot(root)
    leak = leakage_audit(fx, audit, candidates) if gens is not None else {
        "zero_leakage": None, "note": "live mode: generator inputs are built by repo_apex from the base repo only"}
    report.update({
        "adapter_status": res.adapter_status,
        "apex_language": res.language,
        "chosen_name": res.chosen_name,
        "reason": res.reason,
        "expected_chosen": fx.expected_chosen if candidate_source == "fixture" else None,
        "public_ok": {n: bool(v.get("ok")) for n, v in res.public_results.items()},
        "scores_by_name": res.scores_by_name,
        "total_generated_tests": res.total_generated_tests,
        "valid_tests": res.valid_tests,
        "differential": res.differential,
        "cegis": _cegis_summary(res.cegis),
        "anti_hardcoding": anti,
        "candidate_hidden_ok": cand_hidden,
        "anchor_hidden_ok": anchor_hidden_ok,
        "chosen_hidden_ok": chosen_hidden_ok,
        "oracle_hidden_ok": oracle_hidden_ok,
        "reversal": bool(oracle_hidden_ok and not chosen_hidden_ok),
        "orig_repo_unmodified": after == before,
        "orig_repo_tree_sha256": before["tree_sha256"],
        "leakage": leak,
        "generator_calls": dict(audit.calls) if gens is not None else None,
        "token_usage": _sum_usage(gen_usage, res.token_usage),
        "wall_s": res.wall_s,
        "total_wall_s": round(time.monotonic() - t0, 2),
    })
    return report


# ==================================================================================================
# Whole benchmark
# ==================================================================================================


def summarize(reports: Sequence[Mapping[str, Any]], *, mode: str) -> dict[str, Any]:
    n = len(reports)
    langs: dict[str, int] = {}
    for r in reports:
        langs[str(r.get("language"))] = langs.get(str(r.get("language")), 0) + 1
    traps = [r for r in reports if (r.get("anti_hardcoding") or {}).get("trap")]
    return {
        "mode": mode,
        "repos": n,
        "languages": langs,
        "chosen_hidden_pass": sum(bool(r.get("chosen_hidden_ok")) for r in reports),
        "oracle_hidden_pass": sum(bool(r.get("oracle_hidden_ok")) for r in reports),
        "anchor_hidden_pass": sum(bool(r.get("anchor_hidden_ok")) for r in reports),
        "reversals": sum(bool(r.get("reversal")) for r in reports),
        "orig_repo_unmodified": sum(bool(r.get("orig_repo_unmodified")) for r in reports),
        "zero_leakage": sum((r.get("leakage") or {}).get("zero_leakage") is True for r in reports),
        "matched_expected_choice": sum(
            bool(r.get("expected_chosen")) and r.get("chosen_name") == r.get("expected_chosen") for r in reports),
        "differential_triggered": sum(bool((r.get("differential") or {}).get("triggered")) for r in reports),
        "cegis_accepted": sum(bool((r.get("cegis") or {}).get("accepted")) for r in reports),
        "unanimous_rescues": sum((r.get("cegis") or {}).get("mode") == "unanimous_rescue"
                                 and bool((r.get("cegis") or {}).get("accepted")) for r in reports),
        "anti_hardcoding_traps": len(traps),
        "anti_hardcoding_traps_rejected": sum(bool(r["anti_hardcoding"]["trap"].get("rejected")) for r in traps),
        "trap_controls_hack_accepted_without_gate": sum(
            bool(r["anti_hardcoding"].get("control_without_gate", {}).get("hack_accepted")) for r in traps),
        "trap_hack_hidden_pass": sum(bool(r["anti_hardcoding"]["trap"].get("hack_hidden_ok")) for r in traps),
        "errors": sum(bool(r.get("error")) for r in reports),
        "token_usage": _sum_usage(*(r.get("token_usage") for r in reports)),
        "wall_s": round(sum(float(r.get("total_wall_s") or 0.0) for r in reports), 2),
    }


def write_json_atomic(path: Path | str, obj: Any) -> None:
    """Write `obj` as indented JSON via a same-directory temp file + `os.replace` (never a torn file)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(obj, indent=2, sort_keys=False) + "\n")
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _error_report(fx: PrRepoFixture, exc: BaseException, wall_s: float) -> dict[str, Any]:
    """A failed-repo record for an exception escaping `run_repo` (transient HTTP / timeout / OS errors).
    Only the exception type and message are kept: no traceback, so no host paths or secrets leak."""
    msg = str(exc).replace("\n", " ")[:300]
    return {
        "repo": fx.repo_id, "kind": fx.kind, "language": fx.language,
        "error": f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__,
        "reason": "repo_exception", "chosen_name": None, "chosen_hidden_ok": False, "oracle_hidden_ok": False,
        "anchor_hidden_ok": False, "reversal": False, "orig_repo_unmodified": None,
        "token_usage": new_token_usage(), "total_wall_s": round(wall_s, 2),
    }


def run_bench(
    *,
    mode: str = "offline_deterministic",
    repos: Sequence[str] | None = None,
    live: Mapping[str, Any] | None = None,
    generate_candidates: bool = False,
    workdir: Path | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run every selected repository.

    In live mode each repository is isolated: an `Exception` (HTTP error, socket timeout, malformed answer)
    is recorded as that repo's `error` (counted in `summary["errors"]`) and the remaining repos still run.
    When `out_path` is given, the partial `{"summary", "repos", "complete"}` report is written atomically
    after EVERY repository, so an interrupted run never loses finished repos."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "live" and not live:
        raise ValueError("live mode requires base_url / model")
    selected = list(REPOS) if not repos else [REPOS_BY_ID[r] for r in repos]
    own_tmp = workdir is None
    base = Path(tempfile.mkdtemp(prefix="apex_mlpr_")) if own_tmp else Path(workdir)
    reports: list[dict[str, Any]] = []
    try:
        for idx, fx in enumerate(selected):
            t_repo = time.monotonic()
            if mode == "live":
                try:
                    rep = run_repo(fx, base, mode=mode, live=live, generate_candidates=generate_candidates)
                except Exception as exc:  # noqa: BLE001 - per-repo isolation; KeyboardInterrupt still aborts
                    rep = _error_report(fx, exc, time.monotonic() - t_repo)
            else:
                rep = run_repo(fx, base, mode=mode, live=live, generate_candidates=generate_candidates)
            reports.append(rep)
            if out_path:
                write_json_atomic(out_path, {"summary": summarize(reports, mode=mode), "repos": reports,
                                             "complete": idx + 1 == len(selected)})
    finally:
        if own_tmp:
            shutil.rmtree(base, ignore_errors=True)
    return {"summary": summarize(reports, mode=mode), "repos": reports}


def _line(r: Mapping[str, Any]) -> str:
    cg = r.get("cegis") or {}
    trap = (r.get("anti_hardcoding") or {}).get("trap")
    extra = f" trap={'REJECTED' if trap and trap.get('rejected') else 'n/a' if not trap else 'MISSED'}"
    return (
        f"{r['repo']:<20} {r['language']:<10} chosen={str(r.get('chosen_name')):<9} "
        f"hidden={'PASS' if r.get('chosen_hidden_ok') else 'FAIL'} "
        f"oracle={'PASS' if r.get('oracle_hidden_ok') else 'FAIL'} "
        f"reversal={'yes' if r.get('reversal') else 'no'} "
        f"unmodified={'yes' if r.get('orig_repo_unmodified') else 'NO'} "
        f"cegis={cg.get('reason', 'skipped')}{extra} wall={r.get('total_wall_s')}s"
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, default="offline_deterministic")
    ap.add_argument("--repos", default="", help="comma-separated repo ids (default: all 10)")
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key-env", default="APEX_API_KEY",
                    help="name of the environment variable holding the API key (value is never printed)")
    ap.add_argument("--backend-family", default=None)
    ap.add_argument("--generate-candidates", action="store_true",
                    help="live mode: ask the model for the A/B/C candidate patches instead of using fixtures")
    ap.add_argument("--out", default="", help="write the full JSON report to this path")
    ap.add_argument("--json", action="store_true", help="print the full JSON report instead of the summary")
    args = ap.parse_args(argv)

    repos = [r.strip() for r in args.repos.split(",") if r.strip()]
    unknown = [r for r in repos if r not in REPOS_BY_ID]
    if unknown:
        ap.error(f"unknown repo id(s): {', '.join(unknown)}")
    live = None
    if args.mode == "live":
        if not args.model:
            ap.error("--model is required in live mode")
        live = {
            "base_url": args.base_url,
            "model": args.model,
            "api_key": os.environ.get(args.api_key_env, ""),
            "backend_family": args.backend_family,
        }
    elif args.generate_candidates:
        ap.error("--generate-candidates requires --mode live")

    result = run_bench(mode=args.mode, repos=repos or None, live=live, generate_candidates=args.generate_candidates,
                       out_path=args.out or None)
    text = json.dumps(result, indent=2, sort_keys=False)  # `--out` was checkpointed by run_bench per repo
    if args.json:
        print(text)
    else:
        for r in result["repos"]:
            print(_line(r))
        print("SUMMARY " + json.dumps(result["summary"], sort_keys=False))
    s = result["summary"]
    ok = s["errors"] == 0 and s["reversals"] == 0 and s["orig_repo_unmodified"] == s["repos"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
