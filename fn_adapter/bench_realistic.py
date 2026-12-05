"""Bench-Realistic development manifest v1.0 and its local CPU verifier.

The two OOD checkouts are self-contained reductions of pinned upstream sources.
All eight lineages are development-only, including every OOD variant.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from textwrap import dedent
from typing import Mapping


REALISTIC_SYSTEM_PROMPT = (
    "You are maintaining a Python repository. Investigate the reported regression, "
    "repair the implementation, verify your changes and submit them with finish."
)
PUBLIC = "tests/test_public.py"
HIDDEN = "tests/test_hidden.py"
OUTPUT_LIMIT = 12_288


@dataclass(frozen=True)
class RealisticTask:
    task_id: str
    family: str
    prompt: str
    files: dict[str, str]
    hidden_test: str
    reference_edits: dict[str, str]
    public_test_count: int
    hidden_test_count: int
    conflict_group: str | None = None
    upstream: str | None = None
    is_ood: bool = False
    split: str = "dev"
    final_evaluation_excluded: bool = True
    first_valid_actions: tuple[str, ...] = ("list_files", "read_file", "grep_code", "run_tests")
    max_turns: int = 16
    max_turn_tokens: int = 2048
    total_gen_token_budget: int = 16_384
    total_prefill_token_budget: int = 196_608
    total_tool_call_budget: int = 24
    wall_clock_budget_s: float = 900


def _code(value):
    return dedent(value).strip("\n") + "\n"


def _suite(module, cases):
    # Values are independently specified fixtures, never computed by the reference edit.
    rows = "\n".join(f"    ({args!r}, {expected!r})," for args, expected in cases)
    return (
        f"import pytest\nfrom {module} import evaluate\n\n"
        f"CASES = [\n{rows}\n]\n\n"
        "@pytest.mark.parametrize('arguments, expected', CASES)\n"
        "def test_contract(arguments, expected):\n"
        "    actual = evaluate(*arguments)\n"
        "    assert actual == expected\n"
    )


def _contracts(family, prompt, common, dependency, helper, signature, buggy, variants):
    path = f"src/{family}.py"
    header = f"from {dependency} import {helper[0]}\n\n\ndef evaluate({signature}):\n"

    def implementation(body):
        return header + "".join("    " + line + "\n" for line in _code(body).splitlines())

    for name, rule, body, public, hidden in variants:
        yield RealisticTask(
            task_id=f"{family}.{name}", family=family, prompt=prompt,
            files={
                path: implementation(buggy), f"src/{dependency}.py": _code(helper[1]),
                "docs/contract.md": f"# {family}\n\n{common}\n\n{rule}\n",
                PUBLIC: _suite(family, public),
            },
            reference_edits={path: implementation(body)}, hidden_test=_suite(family, hidden),
            public_test_count=len(public), hidden_test_count=len(hidden), conflict_group=family,
        )


def _synthetic_tasks():
    # Three invoice aggregation contracts disagree on half-cent lines of the same SKU.
    invoice = ([("tea", 5), ("tea", 5), ("bun", 5)], 10)
    refund = ([("pen", -5), ("pad", -5), ("pen", -5)], 10)
    for_name = [
        ("per_line", "Round the tax on each line before summing.",
         "return sum(tax(cents, percent) for _, cents in lines)", 3, -3),
        ("per_sku", "Group lines by SKU and round the tax on each group.",
         """
         groups = {}
         for sku, cents in lines:
             groups[sku] = groups.get(sku, 0) + cents
         return sum(tax(subtotal, percent) for subtotal in groups.values())
         """, 2, -2),
        ("per_invoice", "Round once on the signed invoice subtotal.",
         "return tax(sum(cents for _, cents in lines), percent)", 2, -2),
    ]
    # Four lines distinguish all three strategies (4, 3, 2).
    basket = ([("tea", 5), ("tea", 5), ("bun", 5), ("gum", 5)], 10)
    credits = ([("a", -5), ("b", -5), ("b", -5), ("c", -5)], 10)
    billing = []
    for (name, rule, body, first, second), count in zip(for_name, (4, 3, 2)):
        billing.append((name, rule, body,
                        [(invoice, first), (basket, count), (([], 7), 0)],
                        [(refund, second), (credits, -count), (([("x", 125)], 8), 10)]))
    yield from _contracts(
        "billing_tax", "Invoice tax disagrees with the settlement contract.",
        "Lines are (SKU, signed cents). Return tax in cents, using half-away-from-zero rounding.",
        "money", ("tax", """
            def tax(cents, percent):
                numerator = cents * percent
                return (1 if numerator >= 0 else -1) * ((abs(numerator) + 50) // 100)
        """), "lines, percent", "return sum(abs(cents) * percent // 100 for _, cents in lines)", billing)

    ledger = []
    for name, rule, update, value, negative in (
        ("original", "Keep the first posting for each account and key.",
         "items.setdefault(key, amount)", 9, -1),
        ("revision", "Keep the last posting for each account and key.",
         "items[key] = amount", 4, 7),
        ("adjustment", "Accumulate every posting for each account and key.",
         "items[key] = items.get(key, 0) + amount", 13, 6),
    ):
        body = ("accounts = {}\nfor account, key, amount in postings(rows):\n"
                f"    items = accounts.setdefault(account, {{}})\n    {update}\n"
                "return {account: sum(items.values()) for account, items in accounts.items()}")
        ledger.append((name, rule, body, [
            (([("A", "i", 9), ("B", "i", 2), ("A", "i", 4)],), {"A": value, "B": 2}),
            (([],), {})], [
            (([("b", "x", -1), ("b", "y", 5), ("b", "x", 7)],), {"b": negative + 5}),
            (([("a", "x", 0), ("A", "x", -2)],), {"a": 0, "A": -2})]))
    yield from _contracts(
        "ledger_reconcile", "Repair the account balance importer.",
        "Return signed totals by case-sensitive account. Keys are scoped to an account.",
        "posting", ("postings", """
            def postings(rows):
                for account, external_id, cents in rows:
                    yield account.strip(), external_id.strip(), int(cents)
        """), "rows", "return {key: amount for account, key, amount in postings(rows)}", ledger)

    windows = []
    for name, brackets, predicate, count, second in (
        ("ending", "(start, end]", "start < tick <= end", 3, 2),
        ("starting", "[start, end)", "start <= tick < end", 2, 3),
        ("both", "[start, end]", "start <= tick <= end", 4, 4),
    ):
        windows.append((name, f"Count events in {brackets}, including repeated timestamps.",
                        f"start = lower(end, width)\nreturn sum({predicate} for tick in events)",
                        [(([10, 8, 9, 10, 11, 7], 10, 2), count), (([], 0, 1), 0)],
                        [(([-2, 0, -2, -1, 1], 0, 2), second), (([15, 12], 10, 2), 0)]))
    yield from _contracts(
        "rate_window", "Fix the trailing-window telemetry counter.",
        "Events are unsorted integer timestamps. Width is positive.",
        "clock_bounds", ("lower", """
            def lower(end, width):
                if width <= 0:
                    raise ValueError("width must be positive")
                return end - width
        """), "events, end, width", "return sum(tick >= lower(end, width) for tick in events)", windows)

    ranges = []
    for name, rule, comparison, visible, unseen in (
        ("overlap", "Only merge intervals with positive overlap.", "start < previous",
         [(0, 2), (2, 3), (4, 6)], [(-4, -2), (-2, 0), (1, 5)]),
        ("touch", "Also merge touching endpoints.", "start <= previous",
         [(0, 3), (4, 6)], [(-4, 0), (1, 5)]),
        ("bridge", "Also bridge gaps of at most one unit.", "start <= previous + 1",
         [(0, 6)], [(-4, 5)]),
    ):
        ranges.append((name, rule, f"""
            merged = []
            for start, stop in ordered(intervals):
                if merged:
                    left, previous = merged[-1]
                    if {comparison}:
                        merged[-1] = (left, max(previous, stop))
                        continue
                merged.append((start, stop))
            return merged
        """, [(([(4, 6), (0, 2), (2, 3), (0, 1)],), visible), (([],), [])],
            [(([(1, 4), (-2, 0), (3, 5), (-4, -2)],), unseen), (([(5, 7)],), [(5, 7)])]))
    yield from _contracts(
        "interval_merge", "The maintenance calendar returns incorrect occupied intervals.",
        "Return sorted (start, stop) pairs. Ignore empty intervals.",
        "calendar_ranges", ("ordered", """
            def ordered(intervals):
                return sorted((a, b) for a, b in intervals if a < b)
        """), "intervals", "return list(ordered(intervals))", ranges)

    overlay = []
    for name, rule, expression, items, more in (
        ("replace", "An incoming list replaces the old list.", "new", [2, 4], [0, 0]),
        ("extend", "Concatenate the two lists.", "old + new", [1, 2, 2, 4], [0, 1, 0, 0]),
        ("unique", "Concatenate, keeping the first occurrence of each scalar.", "list(dict.fromkeys(old + new))",
         [1, 2, 4], [0, 1]),
    ):
        overlay.append((name, rule,
                        f"return combine(base, patch, lambda old, new: {expression})",
                        [(({"cfg": {"ports": [1, 2], "on": True}}, {"cfg": {"ports": [2, 4]}}),
                          {"cfg": {"ports": items, "on": True}}),
                         (({"stale": 1}, {"stale": None}), {})],
                        [(({"x": [0, 1], "z": 3}, {"x": [0, 0]}), {"x": more, "z": 3}),
                         (({"a": {"b": 2, "c": 1}}, {"a": {"b": None}}), {"a": {"c": 1}})]))
    yield from _contracts(
        "config_overlay", "Layered service configuration loses settings.",
        "Merge mappings recursively, delete keys with a null override, and replace scalar values.",
        "tree_merge", ("combine", """
            def combine(original, incoming, merge_lists):
                if isinstance(original, list) and isinstance(incoming, list):
                    return merge_lists(original, incoming)
                if not isinstance(incoming, dict):
                    return incoming
                result = dict(original) if isinstance(original, dict) else {}
                for key, value in incoming.items():
                    if value is None:
                        result.pop(key, None)
                    else:
                        result[key] = combine(result.get(key), value, merge_lists)
                return result
        """), "base, patch", "return {**base, **patch}", overlay)

    schedules = []
    for name, rule, choice, seq, seq2 in (
        ("asc", "Choose the lexically smallest ready job.", "min(ready)", "abcz", "abdf"),
        ("desc", "Choose the lexically largest ready job.", "max(ready)", "zbca", "dfba"),
        ("fifo", "Choose the ready job earliest in the manifest.", "ready[0]", "bcaz", "dbfa"),
    ):
        schedules.append((name, rule, f"""
            pending = prerequisites(jobs, edges)
            order = []
            while pending:
                ready = [job for job, deps in pending.items() if not deps]
                if not ready:
                    return None
                current = {choice}
                order.append(current)
                del pending[current]
                for deps in pending.values():
                    deps.discard(current)
            return order
        """, [((list("bcaz"), [("b", "c")]), list(seq)),
              ((["a", "b"], [("a", "b"), ("b", "a")]), None)],
            [((list("dbfa"), [("d", "f")]), list(seq2)),
             ((["job"], [("job", "job")]), None), (([], []), [])]))
    yield from _contracts(
        "dag_scheduler", "Repair dependency queue replay and its ready-job tie breaker.",
        "Edges are (prerequisite, dependent). Return None on cycles. Job IDs are unique.",
        "dependencies", ("prerequisites", """
            def prerequisites(jobs, edges):
                requirements = {job: set() for job in jobs}
                for before, after in edges:
                    requirements[after].add(before)
                return requirements
        """), "jobs, edges", "return sorted(prerequisites(jobs, edges))", schedules)


# Reduced checkouts vendored at manifest freeze. No upstream packages needed at runtime.

_CONVERTORS = r'''from __future__ import annotations

import math
import uuid
from typing import Any, ClassVar, Generic, TypeVar

T = TypeVar("T")


class Convertor(Generic[T]):
    regex: ClassVar[str] = ""

    def convert(self, value: str) -> T:
        raise NotImplementedError()  # pragma: no cover

    def to_string(self, value: T) -> str:
        raise NotImplementedError()  # pragma: no cover


class StringConvertor(Convertor[str]):
    regex = "[^/]+"

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        value = str(value)
        assert "/" not in value, "May not contain path separators"
        assert value, "Must not be empty"
        return value


class PathConvertor(Convertor[str]):
    regex = ".*"

    def convert(self, value: str) -> str:
        return str(value)

    def to_string(self, value: str) -> str:
        return str(value)


class IntegerConvertor(Convertor[int]):
    regex = "[0-9]+"

    def convert(self, value: str) -> int:
        return int(value)

    def to_string(self, value: int) -> str:
        value = int(value)
        assert value >= 0, "Negative integers are not supported"
        return str(value)


class FloatConvertor(Convertor[float]):
    regex = r"[0-9]+(\.[0-9]+)?"

    def convert(self, value: str) -> float:
        return float(value)

    def to_string(self, value: float) -> str:
        value = float(value)
        assert value >= 0.0, "Negative floats are not supported"
        assert not math.isnan(value), "NaN values are not supported"
        assert not math.isinf(value), "Infinite values are not supported"
        return ("%0.20f" % value).rstrip("0").rstrip(".")


class UUIDConvertor(Convertor[uuid.UUID]):
    regex = "[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}"

    def convert(self, value: str) -> uuid.UUID:
        return uuid.UUID(value)

    def to_string(self, value: uuid.UUID) -> str:
        return str(value)


CONVERTOR_TYPES: dict[str, Convertor[Any]] = {
    "str": StringConvertor(),
    "path": PathConvertor(),
    "int": IntegerConvertor(),
    "float": FloatConvertor(),
    "uuid": UUIDConvertor(),
}


def register_url_convertor(key: str, convertor: Convertor[Any]) -> None:
    CONVERTOR_TYPES[key] = convertor
'''

_COMPILE_PATH = r'''from __future__ import annotations

import re
from typing import Any, Pattern
from convertors import CONVERTOR_TYPES, Convertor

PARAM_REGEX = re.compile('{([a-zA-Z_][a-zA-Z0-9_]*)(:[a-zA-Z_][a-zA-Z0-9_]*)?}')


def compile_path(
    path: str,
) -> tuple[Pattern[str], str, dict[str, Convertor[Any]]]:
    """
    Given a path string, like: "/{username:str}",
    or a host string, like: "{subdomain}.mydomain.org", return a three-tuple
    of (regex, format, {param_name:convertor}).

    regex:      "/(?P<username>[^/]+)"
    format:     "/{username}"
    convertors: {"username": StringConvertor()}
    """
    is_host = not path.startswith("/")

    path_regex = "^"
    path_format = ""
    duplicated_params: set[str] = set()

    idx = 0
    param_convertors = {}
    for match in PARAM_REGEX.finditer(path):
        param_name, convertor_type = match.groups("str")
        convertor_type = convertor_type.lstrip(":")
        assert convertor_type in CONVERTOR_TYPES, f"Unknown path convertor '{convertor_type}'"
        convertor = CONVERTOR_TYPES[convertor_type]

        path_regex += re.escape(path[idx : match.start()])
        path_regex += f"(?P<{param_name}>{convertor.regex})"

        path_format += path[idx : match.start()]
        path_format += "{%s}" % param_name

        if param_name in param_convertors:
            duplicated_params.add(param_name)

        param_convertors[param_name] = convertor

        idx = match.end()

    if duplicated_params:
        names = ", ".join(sorted(duplicated_params))
        ending = "s" if len(duplicated_params) > 1 else ""
        raise ValueError(f"Duplicated param name{ending} {names} at path {path}")

    if is_host:
        # Align with `Host.matches()` behavior, which ignores port.
        hostname = path[idx:].split(":")[0]
        path_regex += re.escape(hostname) + "$"
    else:
        path_regex += re.escape(path[idx:]) + "$"

    path_format += path[idx:]

    return re.compile(path_regex), path_format, param_convertors
'''

_INI_PARSER = r'''from collections.abc import Mapping
from typing import NamedTuple

from ini_errors import ParseError

COMMENTCHARS = "#;"


class ParsedLine(NamedTuple):
    lineno: int
    section: str | None
    name: str | None
    value: str | None


def parse_ini_data(
    path: str,
    data: str,
    *,
    strip_inline_comments: bool,
    strip_section_whitespace: bool = False,
) -> tuple[Mapping[str, Mapping[str, str]], Mapping[tuple[str, str | None], int]]:
    """Parse INI data and return sections and sources mappings.

    Args:
        path: Path for error messages
        data: INI content as string
        strip_inline_comments: Whether to strip inline comments from values
        strip_section_whitespace: Whether to strip whitespace from section and key names
            (default: False). When True, addresses issue #4 by stripping Unicode whitespace.

    Returns:
        Tuple of (sections_data, sources) where:
        - sections_data: mapping of section -> {name -> value}
        - sources: mapping of (section, name) -> line number
    """
    tokens = parse_lines(
        path,
        data.splitlines(True),
        strip_inline_comments=strip_inline_comments,
        strip_section_whitespace=strip_section_whitespace,
    )

    sources: dict[tuple[str, str | None], int] = {}
    sections_data: dict[str, dict[str, str]] = {}

    for lineno, section, name, value in tokens:
        if section is None:
            raise ParseError(path, lineno, "no section header defined")
        sources[section, name] = lineno
        if name is None:
            if section in sections_data:
                raise ParseError(path, lineno, f"duplicate section {section!r}")
            sections_data[section] = {}
        else:
            if name in sections_data[section]:
                raise ParseError(path, lineno, f"duplicate name {name!r}")
            assert value is not None
            sections_data[section][name] = value

    return sections_data, sources


def parse_lines(
    path: str,
    line_iter: list[str],
    *,
    strip_inline_comments: bool = False,
    strip_section_whitespace: bool = False,
) -> list[ParsedLine]:
    result: list[ParsedLine] = []
    section = None
    for lineno, line in enumerate(line_iter):
        name, data = _parseline(
            path, line, lineno, strip_inline_comments, strip_section_whitespace
        )
        # new value
        if name is not None and data is not None:
            result.append(ParsedLine(lineno, section, name, data))
        # new section
        elif name is not None and data is None:
            if not name:
                raise ParseError(path, lineno, "empty section name")
            section = name
            result.append(ParsedLine(lineno, section, None, None))
        # continuation
        elif name is None and data is not None:
            if not result:
                raise ParseError(path, lineno, "unexpected value continuation")
            last = result.pop()
            if last.name is None:
                raise ParseError(path, lineno, "unexpected value continuation")

            if last.value:
                last = last._replace(value=f"{last.value}\n{data}")
            else:
                last = last._replace(value=data)
            result.append(last)
    return result


def _parseline(
    path: str,
    line: str,
    lineno: int,
    strip_inline_comments: bool,
    strip_section_whitespace: bool,
) -> tuple[str | None, str | None]:
    # blank lines
    if iscommentline(line):
        line = ""
    else:
        line = line.rstrip()
    if not line:
        return None, None
    # section
    if line[0] == "[":
        realline = line
        for c in COMMENTCHARS:
            line = line.split(c)[0].rstrip()
        if line[-1] == "]":
            section_name = line[1:-1]
            # Optionally strip whitespace from section name (issue #4)
            if strip_section_whitespace:
                section_name = section_name.strip()
            return section_name, None
        return None, realline.strip()
    # value
    elif not line[0].isspace():
        try:
            name, value = line.split("=", 1)
            if ":" in name:
                raise ValueError()
        except ValueError:
            try:
                name, value = line.split(":", 1)
            except ValueError:
                raise ParseError(path, lineno, f"unexpected line: {line!r}") from None

        # Strip key name (always for backward compatibility, optionally with unicode awareness)
        key_name = name.strip()

        # Strip value
        value = value.strip()
        # Strip inline comments from values if requested (issue #55)
        if strip_inline_comments:
            for c in COMMENTCHARS:
                value = value.split(c)[0].rstrip()

        return key_name, value
    # continuation
    else:
        line = line.strip()
        # Strip inline comments from continuations if requested (issue #55)
        if strip_inline_comments:
            for c in COMMENTCHARS:
                line = line.split(c)[0].rstrip()
        return None, line


def iscommentline(line: str) -> bool:
    c = line.lstrip()[:1]
    return c in COMMENTCHARS
'''

_INI_ERRORS = r'''from typing import Final


class ParseError(Exception):
    path: Final[str]
    lineno: Final[int]
    msg: Final[str]

    def __init__(self, path: str, lineno: int, msg: str) -> None:
        super().__init__(path, lineno, msg)
        self.path = path
        self.lineno = lineno
        self.msg = msg

    def __str__(self) -> str:
        return f"{self.path}:{self.lineno + 1}: {self.msg}"
'''

_ROUTER_LICENSE = '''Copyright © 2018, [Encode OSS Ltd](https://www.encode.io/).
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
'''

_INI_LICENSE = '''The MIT License (MIT)

Copyright (c) 2010 - 2023 Holger Krekel and others

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''


def _ood_case(family, name, upstream, prompt, docs, sources, license_text, defect,
              public, hidden):
    path, old, new = defect
    fixed = sources[path]
    if fixed.count(old) != 1:
        raise ValueError(f"ambiguous upstream mutation for {name}")
    return RealisticTask(
        task_id=f"{family}.{name}", family=family, prompt=prompt, is_ood=True,
        upstream=upstream, public_test_count=len(public), hidden_test_count=len(hidden),
        files={**sources, path: fixed.replace(old, new), "LICENSE": license_text,
               "docs/compatibility.md": docs + "\n\nSource reduction: " + upstream + "\n",
               PUBLIC: _suite("api", public)},
        hidden_test=_suite("api", hidden), reference_edits={path: fixed},
        max_turns=20, max_turn_tokens=4096, total_gen_token_budget=32_768,
        total_prefill_token_budget=393_216, total_tool_call_budget=30, wall_clock_budget_s=1800,
    )


def _ood_tasks():
    router = {"src/routing.py": _COMPILE_PATH, "src/convertors.py": _CONVERTORS,
              "src/api.py": _code("""
                from routing import compile_path

                def evaluate(template, target):
                    regex, _, convertors = compile_path(template)
                    match = regex.fullmatch(target)
                    if match is None:
                        return None
                    return {key: convertors[key].convert(value)
                            for key, value in match.groupdict().items()}
              """)}
    docs = ("Match the entire target. Literal route components are case-sensitive and "
            "match exactly. Default parameters consume a single nonempty segment. An int "
            "parameter accepts decimal digits and returns a Python integer. A path "
            "parameter consumes the remaining path including slashes and the empty string.")
    route = "src/routing.py"
    convert = "src/convertors.py"
    plain = [(("/users/{name}", "/users/lee"), {"name": "lee"}),
             (("/health", "/HEALTH"), None)]
    for name, defect, public, hidden in (
        ("literal_prefix", (route, "re.escape(path[idx : match.start()])", "path[idx : match.start()]"),
         [((f"/api{mark}v1/{{id:int}}", f"/api{mark}v1/23"), {"id": 23})
          for mark in ("+", "?", "(edge)", "[blue]", "|stable", "^")] +
         [(("/v1.2/{x}", "/v1x2/z"), None)],
         [(("/build(1)/{x}", "/build(1)/ok"), {"x": "ok"}),
          (("/a.b/{x}", "/a-b/c"), None)]),
        ("typed_ids", (convert, "return int(value)", "return value"),
         [(("/teams/{team:int}/users/{user:int}", f"/teams/{a}/users/{b}"),
           {"team": int(a), "user": int(b)}) for a, b in
          [("01", "0"), ("7", "0002"), ("0", "999"), ("11", "1"), ("24", "48"), ("35", "76")]],
         [(("/{n:int}", "/000000007"), {"n": 7}), (("/{n:int}", "/-1"), None)]),
        ("mounted_path", (convert, 'regex = ".*"', 'regex = "[^/]+"'),
         [(("/archive/{rest:path}", "/archive/" + rest), {"rest": rest})
          for rest in ("", "2025/04", "a/b/c", "/mirror", "x/", "assets/theme/main.css")],
         [(("/{rest:path}", "//x//y"), {"rest": "/x//y"}),
          (("/{one}", "/a/b"), None)]),
    ):
        yield _ood_case("mini_http_router", name, "encode/starlette@1.0.0",
                        "A route compatibility test regressed after the matcher refactor.",
                        docs, router, _ROUTER_LICENSE, defect, public + plain, hidden)

    ini = {"src/ini_parser.py": _INI_PARSER, "src/ini_errors.py": _INI_ERRORS,
           "src/api.py": _code("""
                from ini_errors import ParseError
                from ini_parser import parse_ini_data

                def evaluate(data, strip_comments=False, strip_sections=False):
                    try:
                        sections, _ = parse_ini_data(
                            "settings.ini", data, strip_inline_comments=strip_comments,
                            strip_section_whitespace=strip_sections)
                    except ParseError as err:
                        return str(err)
                    return sections
           """)}
    docs = ("Parse = or : assignments. Continuations append a newline between nonempty "
            "segments. Key names are trimmed. Section whitespace is preserved unless "
            "explicitly stripped. Inline # and ; comments in values and continuations are "
            "stripped only when requested. Reject duplicate keys with path and 1-based line.")
    keys = ("port", "listen", "endpoint", "zone", "schema", "target")
    ini_path = "src/ini_parser.py"
    for name, defect, public, hidden in (
        ("continuations", (ini_path, 'f"{last.value}\\n{data}"', 'f"{last.value} {data}"'),
         [((f"[job]\n{key} = first\n    second\n    third\n",), {"job": {key: "first\nsecond\nthird"}})
          for key in keys],
         [(("[A]\ncmd:\n  one\n  two ; note", True), {"A": {"cmd": "one\ntwo"}})]),
        ("section_spaces", (ini_path, "if strip_section_whitespace:", "if not strip_section_whitespace:"),
         [((f"[  {key} ]\nk:1", False, strip),
           {key if strip else f"  {key} ": {"k": "1"}}) for i, key in enumerate(keys)
          for strip in (bool(i % 2),)],
         [(("[\tmain\u2003]\na=1", False, True), {"main": {"a": "1"}}),
          (("[  main ]\nx=3",), {"  main ": {"x": "3"}})]),
        ("duplicate_keys", (ini_path, "if name in sections_data[section]:",
                            "if (section, name) in sections_data[section]:"),
         [((f"[socket]\n{key}: a\n{key}=b",), f"settings.ini:3: duplicate name '{key}'")
          for key in keys],
         [(("[env]\n# comment\n path=bad",), "settings.ini:3: unexpected value continuation"),
          (("[env]\nz=1\nq=2\nz:3",), "settings.ini:4: duplicate name 'z'")]),
    ):
        yield _ood_case("mini_ini_parser", name, "pytest-dev/iniconfig@2.3.0",
                        "Restore compatibility for configuration files in the parser regression suite.",
                        docs, ini, _INI_LICENSE, defect,
                        public + [(("[ok]\nx=y",), {"ok": {"x": "y"}})], hidden)


TASKS = tuple(_synthetic_tasks()) + tuple(_ood_tasks())
TASKS_BY_ID = {task.task_id: task for task in TASKS}


@dataclass(frozen=True)
class PytestResult:
    exit_code: int
    passed_count: int
    failed_count: int
    collected: int
    output: str

    def all_passed(self, expected):
        return self.exit_code == 0 and self.passed_count == self.collected == expected > 0

    def assertion_failure(self, expected):
        return (self.exit_code == 1 and self.failed_count > 0 and
                self.collected == self.passed_count + self.failed_count == expected)


def _posix_mem_limiter(is_posix: bool, cap_bytes: int = 1024 * 1024 * 1024):
    """Return a preexec_fn bounding RLIMIT_AS on POSIX, or None elsewhere."""
    if not is_posix:
        return None

    def _limit_child_mem() -> None:
        import resource

        try:
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            target = cap_bytes if hard == resource.RLIM_INFINITY else min(cap_bytes, hard)
            resource.setrlimit(resource.RLIMIT_AS, (target, hard))
        except (OSError, ValueError):
            pass

    return _limit_child_mem


def _run_real_pytest(src_files: Mapping[str, str], test_files: Mapping[str, str], *,
                     timeout_s: float = 30) -> PytestResult:
    """Run the fixed suite on a fresh checkout. Preserve raw UTF-8 output up to 12 KiB.

    Counts come from JUnit independently of the displayed log. For untrusted agents
    run this worker in a disposable OS sandbox as source code executes under pytest.
    """
    deadline = time.monotonic() + max(0.1, min(30.0, float(timeout_s)))
    with tempfile.TemporaryDirectory(prefix="fn_realistic_") as td:
        root = Path(td)
        for files, dirname in ((src_files, "src"), (test_files, "tests")):
            for rel, content in files.items():
                path = PurePosixPath(rel)
                if (len(path.parts) != 2 or path.parts[0] != dirname or path.suffix != ".py"
                        or not path.stem.isidentifier() or path.as_posix() != rel):
                    raise ValueError(f"unexpected fixture path {rel!r}")
                dest = root / rel
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(content.encode("utf-8"))
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP",
                                                "TMPDIR", "LANG", "APPDATA", "USERPROFILE")
               if key in os.environ}
        env.update(PYTHONPATH=str(root / "src"), PYTHONIOENCODING="utf-8",
                   PYTHONUTF8="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        report = root / "report.xml"
        # Spool output to disk so verbose failures do not consume unbounded memory.
        # Bound child virtual memory on POSIX so runaway agent code gets MemoryError
        # instead of OOM-killing the harness host.
        preexec = _posix_mem_limiter(os.name == "posix")

        with tempfile.TemporaryFile() as log:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-vv", "--tb=long", "-p", "no:cacheprovider",
                 "--rootdir=.", "--noconftest", "--junitxml=report.xml", *sorted(test_files)],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=max(0, deadline - time.monotonic()),
                preexec_fn=preexec,
            )
            log.seek(0)
            output = log.read(OUTPUT_LIMIT).decode("utf-8", errors="ignore")
        if not report.exists():
            return PytestResult(proc.returncode, 0, 0, 0, output)
        cases = ET.parse(report).findall(".//testcase")
        failed = sum(case.find("failure") is not None for case in cases)
        passed = sum(all(case.find(tag) is None for tag in ("failure", "error", "skipped"))
                     for case in cases)
        return PytestResult(proc.returncode, passed, failed, len(cases), output)


class _MemorySrcFinder:
    """Scoped meta_path finder serving in-memory src/<mod>.py fixtures without disk I/O."""

    def __init__(self, sources: dict[str, str]):
        self._sources = sources

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._sources:
            return None
        from importlib.machinery import ModuleSpec

        return ModuleSpec(fullname, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        code = compile(self._sources[module.__name__], f"<mem:src/{module.__name__}.py>", "exec")
        exec(code, module.__dict__)


def _expand_parametrize(fn):
    import inspect
    from itertools import product

    marks = [m for m in getattr(fn, "pytestmark", ()) if getattr(m, "name", None) == "parametrize"]
    combos = [{}]
    for mark in reversed(marks):
        argnames, argvalues = mark.args[0], list(mark.args[1])
        names = [a.strip() for a in argnames.split(",") if a.strip()] if isinstance(argnames, str) else list(argnames)
        next_combos = []
        for base, row in product(combos, argvalues):
            if hasattr(row, "values"):  # pytest.param(...)
                row = row.values
            vals = (row,) if len(names) == 1 and not (isinstance(row, tuple) and len(row) == 1 and len(names) > 1) else tuple(row)
            if len(names) == 1:
                vals = (row,)
            next_combos.append({**base, **dict(zip(names, vals))})
        combos = next_combos
    sig = inspect.signature(fn)
    bound = set(combos[0]) if combos else set()
    unbound = [p.name for p in sig.parameters.values() if p.default is inspect._empty and p.name not in bound]
    return combos, unbound


def _run_in_memory_suite(src_files: Mapping[str, str], test_files: Mapping[str, str]) -> tuple[PytestResult, float]:
    """Execute trusted pure-Python/parametrized pytest suites in memory (~100x faster than cold spawns).

    Falls back transparently to `_run_real_pytest` whenever a test uses external pytest fixtures.
    """
    import types

    sources: dict[str, str] = {}
    for files, dirname in ((src_files, "src"), (test_files, "tests")):
        for rel, content in files.items():
            path = PurePosixPath(rel)
            if (len(path.parts) != 2 or path.parts[0] != dirname or path.suffix != ".py"
                    or not path.stem.isidentifier() or path.as_posix() != rel):
                raise ValueError(f"unexpected fixture path {rel!r}")
            if dirname == "src":
                sources[path.stem] = content

    t0 = time.monotonic()
    finder = _MemorySrcFinder(sources)
    saved_modules = {k: sys.modules[k] for k in sources if k in sys.modules}
    for k in sources:
        sys.modules.pop(k, None)
    sys.meta_path.insert(0, finder)
    passed = failed = errors = collected = 0
    lines: list[str] = []
    try:
        for rel in sorted(test_files):
            mod = types.ModuleType(PurePosixPath(rel).stem)
            exec(compile(test_files[rel], f"<mem:{rel}>", "exec"), mod.__dict__)
            for name, obj in list(mod.__dict__.items()):
                if not (name.startswith("test_") and callable(obj)):
                    continue
                combos, unbound = _expand_parametrize(obj)
                if unbound:
                    return _run_real_pytest(src_files, test_files), time.monotonic() - t0
                for kwargs in combos:
                    collected += 1
                    try:
                        obj(**kwargs)
                        passed += 1
                    except AssertionError as exc:
                        failed += 1
                        lines.append(f"FAILED {rel}::{name} - AssertionError: {exc}")
                    except Exception as exc:
                        errors += 1
                        lines.append(f"ERROR {rel}::{name} - {type(exc).__name__}: {exc}")
    except Exception as exc:
        return PytestResult(2, 0, 0, 0, f"collection error: {type(exc).__name__}: {exc}"), time.monotonic() - t0
    finally:
        sys.meta_path.remove(finder)
        for k in sources:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)

    elapsed = time.monotonic() - t0
    rc = 5 if collected == 0 else (0 if failed == 0 and errors == 0 else 1)
    return PytestResult(rc, passed, failed, collected, "\n".join(lines)[:OUTPUT_LIMIT]), elapsed


def _run_pytest_warm_batch(
    jobs: list[tuple[Mapping[str, str], Mapping[str, str]]],
    *,
    workers: int = 4,
    timeout_s: float = 120.0,
) -> list[tuple[PytestResult, float]]:
    """Run trusted integrity checks in memory with full module isolation and fixture fallback."""
    return [_run_in_memory_suite(src, tests) for src, tests in jobs]


def _source(files):
    return {path: content for path, content in files.items() if path.startswith("src/")}


def content_hash(files):
    payload = json.dumps(files, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


TOOL_ARGS = {
    "list_files": (), "read_file": ("path",), "grep_code": ("pattern",),
    "edit_file": ("path", "old_text", "new_text"), "run_tests": (), "finish": (),
}
_DESCRIPTIONS = {
    "list_files": "List visible repository paths.", "read_file": "Read one visible file.",
    "grep_code": "Find lines containing a literal substring.",
    "edit_file": "Replace exactly one occurrence in an existing Python source file.",
    "run_tests": "Run the public pytest suite.", "finish": "Submit current source changes.",
    "run_python": "Run a read-only Python snippet against current src/ to test edge cases before finish.",
}
REALISTIC_TOOLS = [
    {"type": "function", "function": {"name": name, "description": _DESCRIPTIONS[name],
     "parameters": {"type": "object", "properties": {key: {"type": "string"} for key in args},
                    "required": list(args), "additionalProperties": False}}}
    for name, args in TOOL_ARGS.items()
]


def build_realistic_tools(*, enable_scratch_python: bool = False) -> list[dict]:
    if not enable_scratch_python:
        return REALISTIC_TOOLS
    return [
        *REALISTIC_TOOLS,
        {"type": "function", "function": {
            "name": "run_python",
            "description": _DESCRIPTIONS["run_python"],
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                           "required": ["code"], "additionalProperties": False},
        }},
    ]


def _run_scratch_python(src_files: Mapping[str, str], code: str, *, timeout_s: float = 5.0) -> dict:
    """Execute a read-only Python verification snippet against a disposable copy of src/."""
    with tempfile.TemporaryDirectory(prefix="fn_scratch_") as td:
        root = Path(td)
        for rel, content in src_files.items():
            path = PurePosixPath(rel)
            if (len(path.parts) != 2 or path.parts[0] != "src" or path.suffix != ".py"
                    or not path.stem.isidentifier() or path.as_posix() != rel):
                raise ValueError(f"unexpected source path {rel!r}")
            dest = root / rel
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(content.encode("utf-8"))
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP",
                                                "TMPDIR", "LANG", "APPDATA", "USERPROFILE")
               if key in os.environ}
        env.update(PYTHONPATH=str(root / "src"), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        preexec = _posix_mem_limiter(os.name == "posix")
        with tempfile.TemporaryFile() as log:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=max(0.1, min(5.0, float(timeout_s))),
                preexec_fn=preexec,
            )
            log.seek(0)
            output = log.read(4096).decode("utf-8", errors="ignore")
        return {"exit_code": proc.returncode, "output": output}


class RealisticBenchEnv:
    """Public-only checkout. Structured diagnostics are an opt-in wire format."""

    def __init__(self, task: RealisticTask, *, structured=False, run_pytest=_run_real_pytest,
                 enable_scratch_python: bool = False):
        self.files = dict(task.files)
        self._original = _source(self.files)
        self._run_pytest = run_pytest
        self._expected = task.public_test_count
        self.structured = structured
        self.enable_scratch_python = enable_scratch_python
        self._tool_args = {**TOOL_ARGS, **({"run_python": ("code",)} if enable_scratch_python else {})}
        self.finished = False
        self._previous = None
        self.last_public: PytestResult | None = None

    def diff(self):
        return {k: self.files[k] for k, original in self._original.items() if self.files[k] != original}

    def verify_public(self, timeout_s):
        self.last_public = self._run_pytest(_source(self.files), {PUBLIC: self.files[PUBLIC]},
                                            timeout_s=timeout_s)
        return self.last_public

    def step(self, name: str, arguments: dict, *, timeout_s: float = 30) -> dict:
        error = None
        if (self.finished or name not in self._tool_args or not isinstance(arguments, dict)
                or set(arguments) != set(self._tool_args[name])
                or any(not isinstance(v, str) or (not v and k != "new_text")
                       for k, v in arguments.items())):
            if self.structured and not self.finished and name in self._tool_args:
                expected = sorted(self._tool_args[name])
                hint = "pass {}" if not expected else f"expected exact keys {expected}"
                raw = {"error": f"invalid arguments for {name}: {hint}"}
            else:
                raw = {"error": "invalid tool arguments or session already finished"}
            error = "invalid_args"
        else:
            try:
                raw, error = self._execute(name, arguments, timeout_s)
            except (TimeoutError, subprocess.TimeoutExpired):
                if name == "run_python":
                    raw, error = {"error": "run_python timed out (5s limit)"}, "timeout"
                elif name == "run_tests" and self.structured:
                    raw, error = {"passed": False, "output": "run_tests timed out (30s limit: possible infinite loop)"}, "timeout"
                else:
                    raise
            except Exception as exc:
                raw, error = {"error": str(exc)}, "exception"
        if not self.structured:
            return raw
        state = content_hash(self.files)
        signature = (name, json.dumps(arguments, sort_keys=True), state)
        repeated = signature == self._previous
        self._previous = signature
        return {"result": raw, "ok": error is None, "error_type": error,
                "state_hash": state, "repeated": repeated}

    def _execute(self, name, args, timeout_s):
        if name == "list_files":
            return {"files": sorted(self.files)}, None
        if name == "run_python":
            res = _run_scratch_python(_source(self.files), args["code"], timeout_s=timeout_s)
            return res, None if res["exit_code"] == 0 else "nonzero_exit"
        if name == "run_tests":
            result = self.verify_public(timeout_s)
            ok = result.all_passed(self._expected)
            return {"passed": ok, "output": result.output}, None if ok else "nonzero_exit"
        if name == "finish":
            self.finished = True
            return {"submitted": True}, None
        if name == "grep_code":
            hits = [f"{path}:{n}: {line}" for path, content in sorted(self.files.items())
                    for n, line in enumerate(content.splitlines(), 1) if args["pattern"] in line]
            return {"matches": hits[:50]}, None
        path = args["path"]
        if path not in self.files:
            return {"error": f"missing path: {path}"}, "missing_path"
        if name == "read_file":
            return {"path": path, "content": self.files[path]}, None
        if path not in self._original:
            return {"error": "only source files may be edited"}, "invalid_args"
        old = args["old_text"]
        if self.files[path].count(old) != 1:
            return {"error": "old_text must match exactly once"}, "edit_mismatch"
        self.files[path] = self.files[path].replace(old, args["new_text"], 1)
        self.last_public = None
        if self.structured:
            from .adaptive_plugin import check_python_static_invariants
            chk = check_python_static_invariants(self.files[path], path)
            if chk["syntax_error"]:
                return {"edited": path, "syntax_error": chk["syntax_error"]}, "syntax_error"
            if chk["warnings"]:
                return {"edited": path, "static_warnings": chk["warnings"]}, None
        return {"edited": path}, None


def grade_hidden(task: RealisticTask, edits: Mapping[str, str]) -> bool:
    src = _source(task.files)
    if not edits or not edits.keys() <= src.keys():
        raise ValueError("expected a nonempty source diff")
    try:
        result = _run_real_pytest({**src, **edits}, {HIDDEN: task.hidden_test})
    except (TimeoutError, subprocess.TimeoutExpired):
        return False
    return result.all_passed(task.hidden_test_count)


def verify_realistic_benchmark_integrity():
    from concurrent.futures import ThreadPoolExecutor

    counts = Counter(t.family for t in TASKS)
    ood = [t for t in TASKS if t.is_ood]
    if (len(TASKS_BY_ID) != len(TASKS) or len(TASKS) != 24 or len(counts) != 8
            or set(counts.values()) != {3} or len(ood) != 6 or len({t.family for t in ood}) != 2
            or len({t.upstream for t in ood}) != 2 or not all(t.upstream for t in ood)
            or not all(t.final_evaluation_excluded and t.split == "dev" for t in TASKS)):
        raise AssertionError("manifest cardinality, OOD lineage or split changed")
    lineage = {}
    groups = defaultdict(list)
    checks = []
    for task in TASKS:
        src = _source(task.files)
        if (len(src) < 2 or lineage.setdefault(content_hash(src), task.family) != task.family
                or not task.reference_edits.keys() <= src.keys() or HIDDEN in task.files):
            raise AssertionError(f"invalid checkout {task.task_id}")
        if task.conflict_group:
            groups[task.conflict_group].append(task)
        for path, suite, count in ((PUBLIC, task.files[PUBLIC], task.public_test_count),
                                   (HIDDEN, task.hidden_test, task.hidden_test_count)):
            checks.append((task.task_id, src, path, suite, count, False))
            checks.append((task.task_id, {**src, **task.reference_edits}, path, suite, count, True))
    cross = 0
    for members in groups.values():
        if len(members) < 2 or len({content_hash(_source(t.files)) for t in members}) != 1:
            raise AssertionError("conflict group needs a shared starting checkout")
        for target in members:
            for other in members:
                if target != other:
                    checks.append((f"{other.task_id} -> {target.task_id}",
                                   {**_source(target.files), **other.reference_edits},
                                   HIDDEN, target.hidden_test, target.hidden_test_count, False))
                    cross += 1

    results = _run_pytest_warm_batch([(src, {path: suite}) for _, src, path, suite, _, _ in checks])
    for (label, _, path, _, count, should_pass), (result, _) in zip(checks, results):
        valid = result.all_passed(count) if should_pass else result.assertion_failure(count)
        if not valid:
            raise AssertionError(f"{label} {path}: expected pass={should_pass}\n{result.output}")
    return {"integrity_passed": True, "total_tasks": len(TASKS), "families": len(counts),
            "ood_tasks": len(ood), "cross_patch_checks": cross, "pytest_runs": len(checks)}
