"""Strictly Disjoint 30-Task Multi-File Coding Suite for On-Policy Failure-Recovery RFT Training.

Zero overlap with `hard10`, `unseen6`, `direct8`, or `Bench-Realistic(24)`.
Every task has:
  - `docs/spec.md`, `src/core.py`, `src/api.py`, `tests/test_public.py`
  - Starter implementation that fails both public and hidden tests
  - Reference implementation passing both public and hidden tests under 1s
  - `split="train"` and `final_evaluation_excluded=True`
"""

from __future__ import annotations

from textwrap import dedent
from typing import Any

from .bench_hard_eval import DIRECT_REGRESSION_TASKS, HARD_AGENT_TASKS
from .bench_realistic import HIDDEN, PUBLIC, RealisticTask, TASKS as REALISTIC_TASKS, _run_pytest_warm_batch, _source
from .bench_unseen_hard import UNSEEN_HARD_TASKS


def _c(s: str) -> str:
    return dedent(s).strip("\n") + "\n"


def _mk(
    task_id: str,
    prompt: str,
    spec: str,
    starter_core: str,
    starter_api: str,
    ref_core: str,
    ref_api: str,
    pub_test: str,
    hid_test: str,
    *,
    pub_count: int = 1,
    hid_count: int = 1,
) -> RealisticTask:
    return RealisticTask(
        task_id=task_id,
        family=f"train_{task_id}",
        prompt=prompt,
        files={
            "docs/spec.md": _c(spec),
            "src/core.py": _c(starter_core),
            "src/api.py": _c(starter_api),
            PUBLIC: _c(pub_test),
        },
        hidden_test=_c(hid_test),
        reference_edits={"src/core.py": _c(ref_core), "src/api.py": _c(ref_api)},
        public_test_count=pub_count,
        hidden_test_count=hid_count,
        is_ood=False,
        split="train",
        final_evaluation_excluded=True,
    )


TRAIN_CODING_TASKS: tuple[RealisticTask, ...] = (
    # 1. Rollback Union-Find
    _mk(
        "union_find_rollback",
        "Implement a Disjoint Set Union supporting checkpoints and rollback.",
        """
        # Rollback DSU
        Implement `RollbackDSU(n)` in `src/core.py` and `evaluate(n, ops)` in `src/api.py`.
        Ops:
        - `("union", a, b)` -> returns bool (True if merged, False if already connected)
        - `("same", a, b)` -> returns bool
        - `("size", a)` -> returns component size of `a`
        - `("components",)` -> returns current number of connected components
        - `("snap",)` -> returns integer snapshot token (checkpoint)
        - `("rollback", snap)` -> rolls back all unions performed after `snap` (no-op if snap >= current history); returns current component count.
        Must NOT use path compression that breaks rollback; use union by size.
        Raise ValueError on out-of-range node index or negative snap.
        """,
        """
        class RollbackDSU:
            def __init__(self, n):
                self.n = n
            def union(self, a, b):
                return False
        """,
        """
        from core import RollbackDSU
        def evaluate(n, ops):
            return []
        """,
        """
        class RollbackDSU:
            def __init__(self, n: int):
                if n < 0:
                    raise ValueError("n must be >= 0")
                self.n = n
                self.parent = list(range(n))
                self.sz = [1] * n
                self.comp = n
                self.history = []

            def _chk(self, x: int):
                if not (0 <= x < self.n):
                    raise ValueError("index out of range")

            def find(self, x: int) -> int:
                self._chk(x)
                while self.parent[x] != x:
                    x = self.parent[x]
                return x

            def union(self, a: int, b: int) -> bool:
                ra, rb = self.find(a), self.find(b)
                if ra == rb:
                    return False
                if self.sz[ra] < self.sz[rb]:
                    ra, rb = rb, ra
                self.history.append((rb, self.parent[rb], ra, self.sz[ra]))
                self.parent[rb] = ra
                self.sz[ra] += self.sz[rb]
                self.comp -= 1
                return True

            def same(self, a: int, b: int) -> bool:
                return self.find(a) == self.find(b)

            def size(self, a: int) -> int:
                return self.sz[self.find(a)]

            def snap(self) -> int:
                return len(self.history)

            def rollback(self, target: int) -> int:
                if target < 0:
                    raise ValueError("negative snapshot")
                while len(self.history) > target:
                    rb, old_p, ra, old_sz = self.history.pop()
                    self.parent[rb] = old_p
                    self.sz[ra] = old_sz
                    self.comp += 1
                return self.comp
        """,
        """
        from core import RollbackDSU

        def evaluate(n, ops):
            dsu = RollbackDSU(n)
            out = []
            for op in ops:
                kind = op[0]
                if kind == "union":
                    out.append(dsu.union(op[1], op[2]))
                elif kind == "same":
                    out.append(dsu.same(op[1], op[2]))
                elif kind == "size":
                    out.append(dsu.size(op[1]))
                elif kind == "components":
                    out.append(dsu.comp)
                elif kind == "snap":
                    out.append(dsu.snap())
                elif kind == "rollback":
                    out.append(dsu.rollback(op[1]))
                else:
                    raise ValueError(f"unknown op: {kind}")
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [("union", 0, 1), ("snap",), ("union", 1, 2), ("size", 0), ("rollback", 1), ("same", 0, 2)]
            assert evaluate(4, ops) == [True, 1, True, 3, 3, False]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            ops = [
                ("components",), ("union", 0, 1), ("union", 0, 1), ("snap",),
                ("union", 2, 3), ("union", 1, 2), ("size", 3), ("snap",),
                ("union", 3, 4), ("components",), ("rollback", 3), ("same", 0, 4),
                ("same", 0, 3), ("rollback", 1), ("size", 0), ("size", 2), ("rollback", 0), ("components",)
            ]
            assert evaluate(5, ops) == [5, True, False, 1, True, True, 4, 3, True, 1, 2, False, True, 4, 2, 1, 5, 5]
            with pytest.raises(ValueError):
                evaluate(2, [("union", 0, 2)])
            with pytest.raises(ValueError):
                evaluate(2, [("rollback", -1)])
        """,
    ),
    # 2. Weighted Trie Autocomplete
    _mk(
        "trie_prefix_weights",
        "Implement weighted prefix autocomplete with update, delete, and lexicographic tie-breaking.",
        """
        # Weighted Trie Autocomplete
        Implement `WeightedTrie` in `src/core.py` and `evaluate(ops)` in `src/api.py`.
        Ops:
        - `("add", word, delta)`: add `delta` (int) to word's weight (creating word if absent; if resulting weight <= 0, remove word). Returns new weight (0 if removed).
        - `("delete", word)`: remove word if present; returns bool (True if existed).
        - `("top", prefix, k)`: return up to `k` words starting with `prefix`, sorted by `(-weight, word)`. Empty list if `k <= 0` or no matches.
        """,
        """
        class WeightedTrie:
            def __init__(self):
                self.words = {}
            def top(self, prefix, k):
                return []
        """,
        """
        from core import WeightedTrie
        def evaluate(ops):
            return []
        """,
        """
        class _Node:
            __slots__ = ("children", "weight")
            def __init__(self):
                self.children = {}
                self.weight = 0

        class WeightedTrie:
            def __init__(self):
                self.root = _Node()

            def add(self, word: str, delta: int) -> int:
                node = self.root
                path = []
                for ch in word:
                    nxt = node.children.get(ch)
                    if nxt is None:
                        nxt = _Node()
                        node.children[ch] = nxt
                    path.append((node, ch, nxt))
                    node = nxt
                node.weight += int(delta)
                if node.weight <= 0:
                    node.weight = 0
                    for parent, ch, cur in reversed(path):
                        if cur.weight == 0 and not cur.children:
                            del parent.children[ch]
                        else:
                            break
                    return 0
                return node.weight

            def delete(self, word: str) -> bool:
                node = self.root
                path = []
                for ch in word:
                    nxt = node.children.get(ch)
                    if nxt is None:
                        return False
                    path.append((node, ch, nxt))
                    node = nxt
                if node.weight <= 0:
                    return False
                node.weight = 0
                for parent, ch, cur in reversed(path):
                    if cur.weight == 0 and not cur.children:
                        del parent.children[ch]
                    else:
                        break
                return True

            def top(self, prefix: str, k: int) -> list[str]:
                if k <= 0:
                    return []
                node = self.root
                for ch in prefix:
                    node = node.children.get(ch)
                    if node is None:
                        return []
                found = []
                stack = [(node, prefix)]
                while stack:
                    cur, w = stack.pop()
                    if cur.weight > 0:
                        found.append((-cur.weight, w))
                    for ch, nxt in cur.children.items():
                        stack.append((nxt, w + ch))
                found.sort()
                return [w for _, w in found[:k]]
        """,
        """
        from core import WeightedTrie

        def evaluate(ops):
            trie = WeightedTrie()
            out = []
            for op in ops:
                kind = op[0]
                if kind == "add":
                    out.append(trie.add(op[1], op[2]))
                elif kind == "delete":
                    out.append(trie.delete(op[1]))
                elif kind == "top":
                    out.append(trie.top(op[1], op[2]))
                else:
                    raise ValueError(kind)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [("add", "app", 5), ("add", "apple", 5), ("add", "apricot", 8), ("top", "ap", 2)]
            assert evaluate(ops) == [5, 5, 8, ["apricot", "app"]]
        """,
        """
        from api import evaluate
        def test_hidden():
            ops = [
                ("add", "cat", 3), ("add", "car", 3), ("add", "cart", 1),
                ("top", "ca", 3), ("add", "car", -3), ("top", "ca", 3),
                ("delete", "car"), ("delete", "cat"), ("top", "ca", 2),
                ("add", "", 2), ("top", "", 2), ("top", "z", 5), ("top", "", 0)
            ]
            assert evaluate(ops) == [
                3, 3, 1, ["car", "cat", "cart"], 0, ["cat", "cart"],
                False, True, ["cart"], 2, ["", "cart"], [], []
            ]
        """,
    ),
    # 3. 5-Field Cron Next Tick
    _mk(
        "cron_next_tick",
        "Parse 5-field cron expressions and compute the next firing timestamp strictly after start.",
        """
        # 5-Field Cron Next Tick
        Implement `parse_cron(expr)` in `src/core.py` and `evaluate(expr, start_iso)` in `src/api.py`.
        Fields: `minute(0-59) hour(0-23) dom(1-31) month(1-12) dow(0-6, 0=Sun, 7=Sun)`.
        Supports `*`, `a`, `a-b`, `*/s`, `a-b/s`, comma-separated lists.
        Standard Vixie cron rule: if BOTH `dom` and `dow` are restricted (not `*`), a date matches if EITHER `dom` OR `dow` matches. Otherwise BOTH must match.
        `evaluate(expr, start_iso)` takes ISO `"YYYY-MM-DDTHH:MM"` and returns the earliest strictly later firing time `"YYYY-MM-DDTHH:MM"`.
        Raise ValueError for invalid expressions or out-of-range values.
        """,
        """
        def parse_cron(expr: str):
            return {}
        """,
        """
        from core import parse_cron
        def evaluate(expr: str, start_iso: str) -> str:
            return start_iso
        """,
        """
        from datetime import datetime, timedelta

        def _parse_field(field: str, lo: int, hi: int, *, allow_seven_sun: bool = False) -> tuple[set[int], bool]:
            is_star = (field == "*")
            vals = set()
            for part in field.split(","):
                if not part:
                    raise ValueError("empty cron part")
                if "/" in part:
                    base, step_s = part.split("/", 1)
                    step = int(step_s)
                    if step <= 0:
                        raise ValueError("non-positive step")
                else:
                    base, step = part, 1
                if base == "*":
                    a, b = lo, hi
                elif "-" in base:
                    a_s, b_s = base.split("-", 1)
                    a, b = int(a_s), int(b_s)
                    if a > b:
                        raise ValueError("inverted range")
                else:
                    a = int(base)
                    b = hi if "/" in part else a
                max_hi = 7 if allow_seven_sun else hi
                if a < lo or b > max_hi:
                    raise ValueError("out of range")
                for v in range(a, b + 1, step):
                    vals.add(0 if (allow_seven_sun and v == 7) else v)
            if not vals:
                raise ValueError("empty field")
            return vals, is_star

        def parse_cron(expr: str):
            parts = expr.strip().split()
            if len(parts) != 5:
                raise ValueError("cron requires 5 fields")
            mins, _ = _parse_field(parts[0], 0, 59)
            hours, _ = _parse_field(parts[1], 0, 23)
            doms, dom_star = _parse_field(parts[2], 1, 31)
            months, _ = _parse_field(parts[3], 1, 12)
            dows, dow_star = _parse_field(parts[4], 0, 6, allow_seven_sun=True)
            return {
                "mins": sorted(mins),
                "hours": sorted(hours),
                "doms": doms,
                "months": months,
                "dows": dows,
                "dom_star": dom_star,
                "dow_star": dow_star,
            }

        def next_tick(spec: dict, start_iso: str) -> str:
            dt = datetime.strptime(start_iso, "%Y-%m-%dT%H:%M") + timedelta(minutes=1)
            limit = dt.year + 8
            while dt.year <= limit:
                if dt.month not in spec["months"]:
                    y, m = (dt.year + 1, 1) if dt.month == 12 else (dt.year, dt.month + 1)
                    dt = datetime(y, m, 1, 0, 0)
                    continue
                dow = (dt.weekday() + 1) % 7  # 0=Sun..6=Sat
                dom_ok = dt.day in spec["doms"]
                dow_ok = dow in spec["dows"]
                day_ok = (dom_ok or dow_ok) if (not spec["dom_star"] and not spec["dow_star"]) else (dom_ok and dow_ok)
                if not day_ok:
                    dt = (dt + timedelta(days=1)).replace(hour=0, minute=0)
                    continue
                if dt.hour not in spec["hours"]:
                    nh = [h for h in spec["hours"] if h > dt.hour]
                    if nh:
                        dt = dt.replace(hour=nh[0], minute=spec["mins"][0])
                    else:
                        dt = (dt + timedelta(days=1)).replace(hour=0, minute=0)
                    continue
                if dt.minute not in spec["mins"]:
                    nm = [m for m in spec["mins"] if m > dt.minute]
                    if nm:
                        dt = dt.replace(minute=nm[0])
                    else:
                        dt = (dt + timedelta(hours=1)).replace(minute=0)
                    continue
                return dt.strftime("%Y-%m-%dT%H:%M")
            raise ValueError("no matching tick within 8 years")
        """,
        """
        from core import next_tick, parse_cron

        def evaluate(expr: str, start_iso: str) -> str:
            return next_tick(parse_cron(expr), start_iso)
        """,
        """
        from api import evaluate
        def test_public():
            assert evaluate("*/15 9-17 * * 1-5", "2026-01-02T17:45") == "2026-01-05T09:00"
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            # Leap day
            assert evaluate("0 0 29 2 *", "2025-01-01T00:00") == "2028-02-29T00:00"
            # Vixie DOM OR DOW rule: 15th OR Sunday(7)
            assert evaluate("30 8 15 * 7", "2026-01-10T09:00") == "2026-01-11T08:30"
            assert evaluate("30 8 15 * 7", "2026-01-11T08:30") == "2026-01-15T08:30"
            with pytest.raises(ValueError):
                evaluate("60 * * * *", "2026-01-01T00:00")
            with pytest.raises(ValueError):
                evaluate("0 0 * *", "2026-01-01T00:00")
        """,
    ),
    # 4. RFC-4180 CSV Parser & Serializer
    _mk(
        "rfc4180_csv_parser",
        "Implement strict RFC-4180 CSV parsing (multiline quoted fields, doubled quotes) and canonical serialization.",
        """
        # RFC-4180 CSV Codec
        Implement `parse_csv(text, delimiter=",")` and `dump_csv(rows, delimiter=",")` in `src/core.py`,
        and `evaluate(mode, payload, delimiter=",")` in `src/api.py` (`mode` is `"parse"` or `"dump"`).
        Rules:
        - Handles `\\r\\n` and `\\n` line endings outside quotes; preserves embedded newlines inside quotes.
        - Inside quoted field, `""` unescapes to `"`.
        - Unterminated quote or stray characters after closing quote before delimiter/EOL raises `ValueError`.
        - Empty input `""` parses to `[]`. Trailing newline after last record does NOT add an extra empty row.
        - `dump_csv` quotes fields containing delimiter, `"`, `\\r`, or `\\n`, doubling `"`, joining rows with `\\n`.
        """,
        """
        def parse_csv(text: str, delimiter: str = ","):
            return [line.split(delimiter) for line in text.splitlines()]
        def dump_csv(rows, delimiter: str = ","):
            return "\\n".join(delimiter.join(r) for r in rows)
        """,
        """
        from core import dump_csv, parse_csv
        def evaluate(mode, payload, delimiter=","):
            return parse_csv(payload, delimiter) if mode == "parse" else dump_csv(payload, delimiter)
        """,
        """
        def parse_csv(text: str, delimiter: str = ",") -> list[list[str]]:
            if len(delimiter) != 1 or delimiter in ('"', "\\r", "\\n"):
                raise ValueError("invalid delimiter")
            if not text:
                return []
            rows: list[list[str]] = []
            row: list[str] = []
            i, n = 0, len(text)
            while i < n:
                if text[i] == '"':
                    i += 1
                    buf = []
                    closed = False
                    while i < n:
                        ch = text[i]
                        if ch == '"':
                            if i + 1 < n and text[i + 1] == '"':
                                buf.append('"')
                                i += 2
                            else:
                                closed = True
                                i += 1
                                break
                        else:
                            buf.append(ch)
                            i += 1
                    if not closed:
                        raise ValueError("unterminated quoted field")
                    row.append("".join(buf))
                    if i < n:
                        if text[i] == delimiter:
                            i += 1
                            if i == n:
                                row.append("")
                        elif text[i] == "\\r" and i + 1 < n and text[i + 1] == "\\n":
                            rows.append(row)
                            row = []
                            i += 2
                        elif text[i] == "\\n":
                            rows.append(row)
                            row = []
                            i += 1
                        else:
                            raise ValueError("unexpected char after closing quote")
                    else:
                        rows.append(row)
                        row = []
                else:
                    start = i
                    while i < n and text[i] not in (delimiter, "\\r", "\\n"):
                        if text[i] == '"':
                            raise ValueError("quote inside unquoted field")
                        i += 1
                    row.append(text[start:i])
                    if i < n:
                        if text[i] == delimiter:
                            i += 1
                            if i == n:
                                row.append("")
                                rows.append(row)
                                row = []
                        elif text[i] == "\\r" and i + 1 < n and text[i + 1] == "\\n":
                            rows.append(row)
                            row = []
                            i += 2
                        elif text[i] == "\\n":
                            rows.append(row)
                            row = []
                            i += 1
                        else:
                            raise ValueError("lone CR")
                    else:
                        rows.append(row)
                        row = []
            if row:
                rows.append(row)
            return rows

        def dump_csv(rows, delimiter: str = ",") -> str:
            if len(delimiter) != 1 or delimiter in ('"', "\\r", "\\n"):
                raise ValueError("invalid delimiter")
            out_lines = []
            for row in rows:
                encoded = []
                for field in row:
                    s = str(field)
                    if any(c in s for c in (delimiter, '"', "\\r", "\\n")):
                        encoded.append('"' + s.replace('"', '""') + '"')
                    else:
                        encoded.append(s)
                out_lines.append(delimiter.join(encoded))
            return "\\n".join(out_lines)
        """,
        """
        from core import dump_csv, parse_csv

        def evaluate(mode, payload, delimiter=","):
            if mode == "parse":
                return parse_csv(payload, delimiter)
            if mode == "dump":
                return dump_csv(payload, delimiter)
            raise ValueError(mode)
        """,
        """
        from api import evaluate
        def test_public():
            raw = 'a,"b,c","d""e\\nf"\\r\\n1,2,3\\r\\n'
            assert evaluate("parse", raw) == [["a", "b,c", 'd"e\\nf'], ["1", "2", "3"]]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            rows = [["k", "v"], ["x;y", 'say "hi"\\nnow'], ["", ""]]
            dumped = evaluate("dump", rows, ";")
            assert evaluate("parse", dumped, ";") == rows
            assert evaluate("parse", "") == []
            assert evaluate("parse", "a,") == [["a", ""]]
            with pytest.raises(ValueError):
                evaluate("parse", '"unterminated')
            with pytest.raises(ValueError):
                evaluate("parse", '"abc"x,2')
        """,
    ),
    # 5. HTTP/1.1 Chunked Transfer-Encoding Streaming Decoder
    _mk(
        "http_chunked_codec",
        "Implement a streaming HTTP/1.1 chunked transfer-encoding decoder with chunk extensions and trailers.",
        """
        # HTTP/1.1 Chunked Decoder
        Implement `ChunkedDecoder` in `src/core.py` and `evaluate(chunks)` in `src/api.py`.
        `chunks` is a list of `bytes` fragments fed sequentially to `decoder.feed(part)`.
        Returns `(body: bytes, trailers: dict[str, str], complete: bool)`.
        Rules:
        - Chunk size line: `<hex-size>[;<ext>]\\r\\n` followed by `<size>` bytes and `\\r\\n`.
        - Terminal chunk `0[;<ext>]\\r\\n` followed by zero or more `Key: Value\\r\\n` trailer headers (lowercased keys, stripped values) and a final `\\r\\n`.
        - Must work regardless of arbitrary byte-level fragmentation (even 1 byte at a time!).
        - Malformed hex size, missing `\\r\\n` after chunk data, or extra bytes after final `\\r\\n` raises `ValueError`.
        """,
        """
        class ChunkedDecoder:
            def __init__(self):
                self.body = bytearray()
            def feed(self, data: bytes):
                pass
        """,
        """
        from core import ChunkedDecoder
        def evaluate(chunks):
            return b"", {}, False
        """,
        """
        class ChunkedDecoder:
            def __init__(self):
                self._buf = bytearray()
                self.body = bytearray()
                self.trailers: dict[str, str] = {}
                self.state = "SIZE"
                self._need = 0
                self.complete = False

            def feed(self, data: bytes) -> None:
                if self.complete and data:
                    raise ValueError("trailing data after complete chunked body")
                self._buf.extend(data)
                while True:
                    if self.state == "SIZE":
                        idx = self._buf.find(b"\\r\\n")
                        if idx == -1:
                            return
                        line = bytes(self._buf[:idx]).decode("ascii")
                        del self._buf[:idx + 2]
                        size_str = line.split(";", 1)[0].strip()
                        if not size_str:
                            raise ValueError("empty chunk size")
                        try:
                            size = int(size_str, 16)
                        except ValueError as exc:
                            raise ValueError("invalid hex chunk size") from exc
                        if size < 0:
                            raise ValueError("negative chunk size")
                        if size == 0:
                            self.state = "TRAILERS"
                        else:
                            self._need = size
                            self.state = "DATA"
                    elif self.state == "DATA":
                        if len(self._buf) < self._need + 2:
                            return
                        self.body.extend(self._buf[:self._need])
                        if self._buf[self._need:self._need + 2] != b"\\r\\n":
                            raise ValueError("missing CRLF after chunk data")
                        del self._buf[:self._need + 2]
                        self.state = "SIZE"
                    elif self.state == "TRAILERS":
                        idx = self._buf.find(b"\\r\\n")
                        if idx == -1:
                            return
                        if idx == 0:
                            del self._buf[:2]
                            self.complete = True
                            self.state = "DONE"
                            if self._buf:
                                raise ValueError("extra bytes after terminator")
                            return
                        line = bytes(self._buf[:idx]).decode("ascii")
                        del self._buf[:idx + 2]
                        if ":" not in line:
                            raise ValueError("malformed trailer line")
                        k, v = line.split(":", 1)
                        self.trailers[k.strip().lower()] = v.strip()
                    else:
                        if self._buf:
                            raise ValueError("extra bytes after terminator")
                        return
        """,
        """
        from core import ChunkedDecoder

        def evaluate(chunks):
            dec = ChunkedDecoder()
            for part in chunks:
                dec.feed(part)
            return bytes(dec.body), dict(dec.trailers), dec.complete
        """,
        """
        from api import evaluate
        def test_public():
            raw = b"4;ext=1\\r\\nWiki\\r\\n5\\r\\npedia\\r\\n0\\r\\nX-Check: ok\\r\\n\\r\\n"
            assert evaluate([raw[:7], raw[7:]]) == (b"Wikipedia", {"x-check": "ok"}, True)
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            raw = b"a\\r\\n0123456789\\r\\n0;last=yes\\r\\nETag: abc\\r\\nDigest: sha\\r\\n\\r\\n"
            one_by_one = [bytes([b]) for b in raw]
            assert evaluate(one_by_one) == (b"0123456789", {"etag": "abc", "digest": "sha"}, True)
            assert evaluate([b"3\\r\\nabc\\r\\n"]) == (b"abc", {}, False)
            with pytest.raises(ValueError):
                evaluate([b"zz\\r\\n"])
            with pytest.raises(ValueError):
                evaluate([b"2\\r\\nabXX"])
            with pytest.raises(ValueError):
                evaluate([b"0\\r\\n\\r\\nextra"])
        """,
    ),
    # 6. LRU + Monotonic TTL Cache
    _mk(
        "lru_ttl_cache",
        "Implement an LRU cache with per-key TTL expiration on an explicit monotonic clock.",
        """
        # LRU + TTL Cache
        Implement `LRUTTLCache(capacity)` in `src/core.py` and `evaluate(capacity, ops)` in `src/api.py`.
        Ops carry integer timestamp `now`:
        - `("put", key, val, ttl, now)`: insert/update `key` with expiration `now + ttl` (if `ttl <= 0`, delete key if present and do not store). Evict expired items first before evicting LRU if at capacity. Returns None.
        - `("get", key, now)`: returns value if present and `now < expire_at` (marking as MRU), else None (and purges if expired).
        - `("size", now)`: purges expired entries at `now` and returns count of live keys.
        `capacity <= 0` raises `ValueError`.
        """,
        """
        class LRUTTLCache:
            def __init__(self, capacity):
                self.capacity = capacity
            def put(self, k, v, ttl, now):
                pass
            def get(self, k, now):
                return None
        """,
        """
        from core import LRUTTLCache
        def evaluate(capacity, ops):
            return []
        """,
        """
        from collections import OrderedDict

        class LRUTTLCache:
            def __init__(self, capacity: int):
                if capacity <= 0:
                    raise ValueError("capacity must be > 0")
                self.capacity = capacity
                self._store: OrderedDict[str, tuple[object, int]] = OrderedDict()

            def _purge(self, now: int) -> None:
                dead = [k for k, (_, exp) in self._store.items() if now >= exp]
                for k in dead:
                    del self._store[k]

            def put(self, key: str, val: object, ttl: int, now: int) -> None:
                self._purge(now)
                if ttl <= 0:
                    self._store.pop(key, None)
                    return
                if key in self._store:
                    self._store.move_to_end(key)
                    self._store[key] = (val, now + ttl)
                    return
                if len(self._store) >= self.capacity:
                    self._store.popitem(last=False)
                self._store[key] = (val, now + ttl)

            def get(self, key: str, now: int):
                entry = self._store.get(key)
                if entry is None:
                    return None
                val, exp = entry
                if now >= exp:
                    del self._store[key]
                    return None
                self._store.move_to_end(key)
                return val

            def size(self, now: int) -> int:
                self._purge(now)
                return len(self._store)
        """,
        """
        from core import LRUTTLCache

        def evaluate(capacity, ops):
            cache = LRUTTLCache(capacity)
            out = []
            for op in ops:
                kind = op[0]
                if kind == "put":
                    cache.put(op[1], op[2], op[3], op[4])
                    out.append(None)
                elif kind == "get":
                    out.append(cache.get(op[1], op[2]))
                elif kind == "size":
                    out.append(cache.size(op[1]))
                else:
                    raise ValueError(kind)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [("put", "a", 1, 5, 0), ("put", "b", 2, 10, 1), ("get", "a", 2), ("put", "c", 3, 10, 3), ("get", "b", 4), ("get", "a", 5)]
            assert evaluate(2, ops) == [None, None, 1, None, None, None]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            # Expired key must be purged before evicting live LRU key
            ops = [
                ("put", "a", 1, 5, 0),
                ("put", "b", 2, 100, 1),
                ("put", "c", 3, 100, 5),  # 'a' is expired at t=5, so 'b' MUST survive!
                ("get", "b", 6),
                ("get", "c", 6),
                ("put", "b", 20, 0, 7),   # ttl<=0 deletes 'b'
                ("size", 7),
            ]
            assert evaluate(2, ops) == [None, None, None, 2, 3, None, 1]
            with pytest.raises(ValueError):
                evaluate(0, [])
        """,
    ),
    # 7. SemVer 2.0.0 Range Solver
    _mk(
        "semver_range_solver",
        "Implement SemVer 2.0.0 parsing/ordering and constraint matching (^, ~, >=, >, <=, <, =, ||).",
        """
        # SemVer 2.0.0 Range Solver
        Implement `parse_semver(s)` and `matches_range(ver, expr)` in `src/core.py`,
        and `evaluate(versions, range_expr)` in `src/api.py` returning the highest matching version string (or None).
        Rules:
        - `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`. Build metadata is ignored in precedence.
        - Prerelease has lower precedence than normal release. Dot-separated identifiers: numeric compared as ints, alphanumeric lexicographically, numeric < non-numeric, shorter < longer prefix.
        - `range_expr`: OR-clauses separated by `||`; each clause is space-separated AND comparators.
        - Comparators: `=v`, `>v`, `>=v`, `<v`, `<=v`, `~M.m.p` (`>=M.m.p <(M).(m+1).0`), `^M.m.p` (leftmost non-zero bump: `^1.2.3` -> `>=1.2.3 <2.0.0`, `^0.2.3` -> `>=0.2.3 <0.3.0`, `^0.0.3` -> `>=0.0.3 <0.0.4`).
        - Prerelease versions only match a comparator clause if at least one comparator in that clause has the same `(M,m,p)` and a prerelease tag.
        """,
        """
        def parse_semver(s: str):
            return tuple(int(x) for x in s.split("."))
        def matches_range(ver, expr):
            return False
        """,
        """
        from core import matches_range, parse_semver
        def evaluate(versions, range_expr):
            return None
        """,
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class SemVer:
            major: int
            minor: int
            patch: int
            pre: tuple[str, ...]

            def _pre_key(self):
                if not self.pre:
                    return (1, ())
                parts = []
                for ident in self.pre:
                    if ident.isdigit():
                        parts.append((0, int(ident), ""))
                    else:
                        parts.append((1, 0, ident))
                return (0, tuple(parts))

            def cmp_key(self):
                return (self.major, self.minor, self.patch, self._pre_key())

        def parse_semver(s: str) -> SemVer:
            s = s.strip()
            if "+" in s:
                s = s.split("+", 1)[0]
            if "-" in s:
                core_s, pre_s = s.split("-", 1)
                pre = tuple(pre_s.split("."))
                if any(not p for p in pre):
                    raise ValueError("empty prerelease id")
            else:
                core_s, pre = s, ()
            nums = core_s.split(".")
            if len(nums) != 3 or any(not x.isdigit() for x in nums):
                raise ValueError(f"invalid semver: {s}")
            return SemVer(int(nums[0]), int(nums[1]), int(nums[2]), pre)

        def _expand_comp(tok: str) -> list[tuple[str, SemVer]]:
            if tok.startswith("~"):
                v = parse_semver(tok[1:])
                hi = SemVer(v.major, v.minor + 1, 0, ())
                return [(">=", v), ("<", hi)]
            if tok.startswith("^"):
                v = parse_semver(tok[1:])
                if v.major > 0:
                    hi = SemVer(v.major + 1, 0, 0, ())
                elif v.minor > 0:
                    hi = SemVer(0, v.minor + 1, 0, ())
                else:
                    hi = SemVer(0, 0, v.patch + 1, ())
                return [(">=", v), ("<", hi)]
            for op in (">=", "<=", ">", "<", "="):
                if tok.startswith(op):
                    return [(op, parse_semver(tok[len(op):]))]
            return [("=", parse_semver(tok))]

        def _cmp_one(v: SemVer, op: str, t: SemVer) -> bool:
            vk, tk = v.cmp_key(), t.cmp_key()
            if op == "=":
                return vk == tk
            if op == ">":
                return vk > tk
            if op == ">=":
                return vk >= tk
            if op == "<":
                return vk < tk
            if op == "<=":
                return vk <= tk
            raise ValueError(op)

        def matches_range(ver: SemVer, expr: str) -> bool:
            for clause in expr.split("||"):
                toks = clause.strip().split()
                if not toks:
                    continue
                comps = []
                for tok in toks:
                    comps.extend(_expand_comp(tok))
                if ver.pre:
                    same_tuple_pre = any(
                        t.pre and (t.major, t.minor, t.patch) == (ver.major, ver.minor, ver.patch)
                        for _, t in comps
                    )
                    if not same_tuple_pre:
                        continue
                if all(_cmp_one(ver, op, t) for op, t in comps):
                    return True
            return False
        """,
        """
        from core import matches_range, parse_semver

        def evaluate(versions, range_expr):
            best = None
            best_raw = None
            for raw in versions:
                v = parse_semver(raw)
                if matches_range(v, range_expr):
                    if best is None or v.cmp_key() > best.cmp_key():
                        best = v
                        best_raw = raw
            return best_raw
        """,
        """
        from api import evaluate
        def test_public():
            vers = ["1.2.3", "1.9.0", "2.0.0-alpha.1", "2.0.0"]
            assert evaluate(vers, "^1.2.0") == "1.9.0"
        """,
        """
        from api import evaluate
        def test_hidden():
            vers = ["0.2.3", "0.2.9+build.9", "0.3.0", "0.0.3", "0.0.4", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-beta.1"]
            assert evaluate(vers, "^0.2.3") == "0.2.9+build.9"
            assert evaluate(vers, "^0.0.3") == "0.0.3"
            assert evaluate(vers, ">=1.0.0-alpha.1 <1.0.0") == "1.0.0-beta.1"
            assert evaluate(vers, ">=0.9.0 <2.0.0") is None  # prerelease excluded without matching tuple
            assert evaluate(vers, "~0.2.3 || =0.0.4") == "0.2.9+build.9"
        """,
    ),
    # 8. Myers / Minimal Line Diff & Patch
    _mk(
        "myers_line_diff",
        "Compute a minimal edit script between two lists of lines and apply it back losslessly.",
        """
        # Minimal Line Diff & Apply
        Implement `diff_lines(a, b)` and `apply_diff(a, ops)` in `src/core.py`,
        and `evaluate(a, b)` in `src/api.py` returning `(edit_distance, reconstructed_b, ops_valid)`.
        `diff_lines(a, b)` returns a list of `("eq"|"del"|"ins", line)` tuples of minimum total `del + ins` count.
        `apply_diff(a, ops)` verifies every `"eq"` and `"del"` matches the next line of `a` (raising ValueError on mismatch or unconsumed lines) and returns the patched list.
        """,
        """
        def diff_lines(a, b):
            return []
        def apply_diff(a, ops):
            return list(a)
        """,
        """
        from core import apply_diff, diff_lines
        def evaluate(a, b):
            return 0, [], False
        """,
        """
        def diff_lines(a: list[str], b: list[str]) -> list[tuple[str, str]]:
            n, m = len(a), len(b)
            # DP LCS table (fast for <= 500 lines)
            dp = [[0] * (m + 1) for _ in range(n + 1)]
            for i in range(n - 1, -1, -1):
                ai = a[i]
                row = dp[i]
                nxt = dp[i + 1]
                for j in range(m - 1, -1, -1):
                    if ai == b[j]:
                        row[j] = nxt[j + 1] + 1
                    else:
                        row[j] = nxt[j] if nxt[j] >= row[j + 1] else row[j + 1]
            ops: list[tuple[str, str]] = []
            i = j = 0
            while i < n and j < m:
                if a[i] == b[j]:
                    ops.append(("eq", a[i]))
                    i += 1
                    j += 1
                elif dp[i + 1][j] >= dp[i][j + 1]:
                    ops.append(("del", a[i]))
                    i += 1
                else:
                    ops.append(("ins", b[j]))
                    j += 1
            while i < n:
                ops.append(("del", a[i]))
                i += 1
            while j < m:
                ops.append(("ins", b[j]))
                j += 1
            return ops

        def apply_diff(a: list[str], ops: list[tuple[str, str]]) -> list[str]:
            out: list[str] = []
            idx = 0
            for kind, line in ops:
                if kind == "eq":
                    if idx >= len(a) or a[idx] != line:
                        raise ValueError("eq mismatch")
                    out.append(line)
                    idx += 1
                elif kind == "del":
                    if idx >= len(a) or a[idx] != line:
                        raise ValueError("del mismatch")
                    idx += 1
                elif kind == "ins":
                    out.append(line)
                else:
                    raise ValueError(f"unknown op {kind}")
            if idx != len(a):
                raise ValueError("unconsumed source lines")
            return out
        """,
        """
        from core import apply_diff, diff_lines

        def evaluate(a, b):
            ops = diff_lines(a, b)
            dist = sum(1 for k, _ in ops if k in ("del", "ins"))
            rebuilt = apply_diff(a, ops)
            return dist, rebuilt, rebuilt == list(b)
        """,
        """
        from api import evaluate
        def test_public():
            d, out, ok = evaluate(["a", "b", "c"], ["a", "x", "c", "d"])
            assert (d, out, ok) == (3, ["a", "x", "c", "d"], True)
        """,
        """
        import pytest
        from api import evaluate
        from core import apply_diff
        def test_hidden():
            assert evaluate([], ["x", "y"]) == (2, ["x", "y"], True)
            assert evaluate(["x", "y"], []) == (2, [], True)
            a = ["k", "a", "b", "c", "d", "e"]
            b = ["a", "b", "x", "d", "e", "f"]
            assert evaluate(a, b) == (4, b, True)
            with pytest.raises(ValueError):
                apply_diff(["a"], [("eq", "b")])
        """,
    ),
    # 9. RFC-6902 JSON Patch + RFC-6901 JSON Pointer
    _mk(
        "json_patch_rfc6902",
        "Implement atomic RFC-6902 JSON Patch (add, remove, replace, move, copy, test) with RFC-6901 pointer escaping.",
        """
        # RFC-6902 JSON Patch
        Implement `apply_patch(doc, patch)` in `src/core.py` and `evaluate(doc, patch)` in `src/api.py`.
        Rules:
        - Must NOT mutate `doc` in-place; if any op fails (including `test`), raise `ValueError` atomically.
        - Pointer unescaping: `~1` -> `/`, `~0` -> `~` (in that exact order!).
        - List indices: `"-"` appends for `add`; integer indices must not have leading zeros (except `"0"`).
        - Ops: `add`, `remove`, `replace`, `move`, `copy`, `test`.
        - `move` cannot move a location into a proper child of itself (`from` is a strict prefix of `path`).
        """,
        """
        def apply_patch(doc, patch):
            return doc
        """,
        """
        from core import apply_patch
        def evaluate(doc, patch):
            return apply_patch(doc, patch)
        """,
        """
        from copy import deepcopy

        def _parse_ptr(ptr: str) -> list[str]:
            if ptr == "":
                return []
            if not ptr.startswith("/"):
                raise ValueError(f"invalid pointer: {ptr}")
            return [tok.replace("~1", "/").replace("~0", "~") for tok in ptr[1:].split("/")]

        def _parse_idx(tok: str, length: int, *, allow_end: bool = False) -> int:
            if tok == "-" and allow_end:
                return length
            if not tok.isdigit() or (len(tok) > 1 and tok.startswith("0")):
                raise ValueError(f"invalid array index: {tok}")
            idx = int(tok)
            hi = length if allow_end else length - 1
            if idx < 0 or idx > hi:
                raise ValueError(f"index out of range: {idx}")
            return idx

        def _get(doc, tokens: list[str]):
            cur = doc
            for tok in tokens:
                if isinstance(cur, dict):
                    if tok not in cur:
                        raise ValueError(f"missing key: {tok}")
                    cur = cur[tok]
                elif isinstance(cur, list):
                    cur = cur[_parse_idx(tok, len(cur))]
                else:
                    raise ValueError("cannot traverse scalar")
            return cur

        def _add(doc, tokens: list[str], val):
            if not tokens:
                return deepcopy(val)
            parent = _get(doc, tokens[:-1])
            last = tokens[-1]
            if isinstance(parent, dict):
                parent[last] = deepcopy(val)
            elif isinstance(parent, list):
                idx = _parse_idx(last, len(parent), allow_end=True)
                parent.insert(idx, deepcopy(val))
            else:
                raise ValueError("cannot add to scalar")
            return doc

        def _remove(doc, tokens: list[str]):
            if not tokens:
                raise ValueError("cannot remove root")
            parent = _get(doc, tokens[:-1])
            last = tokens[-1]
            if isinstance(parent, dict):
                if last not in parent:
                    raise ValueError(f"missing key: {last}")
                return doc, parent.pop(last)
            if isinstance(parent, list):
                idx = _parse_idx(last, len(parent))
                return doc, parent.pop(idx)
            raise ValueError("cannot remove from scalar")

        def apply_patch(doc, patch):
            cur = deepcopy(doc)
            for op in patch:
                kind = op.get("op")
                path = _parse_ptr(op["path"])
                if kind == "add":
                    cur = _add(cur, path, op["value"])
                elif kind == "remove":
                    cur, _ = _remove(cur, path)
                elif kind == "replace":
                    if not path:
                        cur = deepcopy(op["value"])
                    else:
                        parent = _get(cur, path[:-1])
                        last = path[-1]
                        if isinstance(parent, dict):
                            if last not in parent:
                                raise ValueError(f"missing key: {last}")
                            parent[last] = deepcopy(op["value"])
                        elif isinstance(parent, list):
                            idx = _parse_idx(last, len(parent))
                            parent[idx] = deepcopy(op["value"])
                        else:
                            raise ValueError("cannot replace on scalar")
                elif kind == "move":
                    src = _parse_ptr(op["from"])
                    if len(src) < len(path) and path[:len(src)] == src:
                        raise ValueError("cannot move into own child")
                    cur, val = _remove(cur, src)
                    cur = _add(cur, path, val)
                elif kind == "copy":
                    src = _parse_ptr(op["from"])
                    val = _get(cur, src)
                    cur = _add(cur, path, val)
                elif kind == "test":
                    actual = _get(cur, path)
                    expected = op["value"]
                    if type(actual) is not type(expected) or actual != expected:
                        raise ValueError("test op failed")
                else:
                    raise ValueError(f"unknown op: {kind}")
            return cur
        """,
        """
        from core import apply_patch

        def evaluate(doc, patch):
            return apply_patch(doc, patch)
        """,
        """
        from api import evaluate
        def test_public():
            doc = {"a/b": [1, 2], "c~d": {"x": 10}}
            patch = [
                {"op": "add", "path": "/a~1b/-", "value": 3},
                {"op": "move", "from": "/c~0d/x", "path": "/y"},
            ]
            assert evaluate(doc, patch) == {"a/b": [1, 2, 3], "c~d": {}, "y": 10}
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            doc = {"arr": [10, 20], "flag": True, "sub": {"k": 1}}
            patch = [
                {"op": "test", "path": "/flag", "value": True},
                {"op": "copy", "from": "/arr/0", "path": "/arr/1"},
                {"op": "replace", "path": "/arr/2", "value": 99},
            ]
            assert evaluate(doc, patch) == {"arr": [10, 10, 99], "flag": True, "sub": {"k": 1}}
            assert doc["arr"] == [10, 20]  # unmutated
            with pytest.raises(ValueError):
                evaluate(doc, [{"op": "test", "path": "/flag", "value": 1}])  # bool != int in JSON
            with pytest.raises(ValueError):
                evaluate(doc, [{"op": "move", "from": "/sub", "path": "/sub/child"}])
            with pytest.raises(ValueError):
                evaluate(doc, [{"op": "add", "path": "/arr/01", "value": 5}])
        """,
    ),
    # 10. Protobuf LEB128 Varint + ZigZag Frame Codec
    _mk(
        "varint_zigzag_frame",
        "Implement LEB128 varint, ZigZag signed integer encoding, and length-delimited frame packing.",
        """
        # Varint + ZigZag Frame Codec
        Implement `encode_zigzag(n)`, `decode_zigzag(u)`, `encode_varint(u)`, `decode_varint(buf, offset)`,
        and `pack_frames(items)` / `unpack_frames(data)` in `src/core.py`.
        `items` is a list of `(signed_int_tag, payload_bytes)` pairs.
        Each frame is `varint(zigzag(tag)) + varint(len(payload)) + payload`.
        `evaluate(items)` returns `(encoded_bytes, decoded_items)`.
        Raise `ValueError` on truncated varint, overlong varint (>10 bytes), or truncated payload.
        """,
        """
        def pack_frames(items):
            return b""
        def unpack_frames(data):
            return []
        """,
        """
        from core import pack_frames, unpack_frames
        def evaluate(items):
            b = pack_frames(items)
            return b, unpack_frames(b)
        """,
        """
        def encode_zigzag(n: int) -> int:
            return (n << 1) if n >= 0 else ((-n << 1) - 1)

        def decode_zigzag(u: int) -> int:
            if u < 0:
                raise ValueError("negative unsigned varint")
            return (u >> 1) ^ -(u & 1)

        def encode_varint(u: int) -> bytes:
            if u < 0:
                raise ValueError("negative varint")
            out = bytearray()
            while True:
                b = u & 0x7F
                u >>= 7
                if u:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    break
            return bytes(out)

        def decode_varint(buf: bytes, offset: int = 0) -> tuple[int, int]:
            val = 0
            shift = 0
            pos = offset
            for _ in range(10):
                if pos >= len(buf):
                    raise ValueError("truncated varint")
                b = buf[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    return val, pos
                shift += 7
            raise ValueError("varint exceeds 10 bytes")

        def pack_frames(items) -> bytes:
            out = bytearray()
            for tag, payload in items:
                if not isinstance(payload, (bytes, bytearray)):
                    raise ValueError("payload must be bytes")
                out.extend(encode_varint(encode_zigzag(int(tag))))
                out.extend(encode_varint(len(payload)))
                out.extend(payload)
            return bytes(out)

        def unpack_frames(data: bytes) -> list[tuple[int, bytes]]:
            res = []
            pos = 0
            n = len(data)
            while pos < n:
                u_tag, pos = decode_varint(data, pos)
                length, pos = decode_varint(data, pos)
                if pos + length > n:
                    raise ValueError("truncated frame payload")
                res.append((decode_zigzag(u_tag), bytes(data[pos:pos + length])))
                pos += length
            return res
        """,
        """
        from core import pack_frames, unpack_frames

        def evaluate(items):
            blob = pack_frames(items)
            return blob, unpack_frames(blob)
        """,
        """
        from api import evaluate
        def test_public():
            items = [(0, b""), (-1, b"hi"), (150, b"xyz")]
            blob, back = evaluate(items)
            assert back == items and len(blob) < 16
        """,
        """
        import pytest
        from api import evaluate
        from core import unpack_frames, decode_varint
        def test_hidden():
            items = [(-(1 << 62), b"neg"), ((1 << 62) - 1, b"pos"), (-2, b"\\x00\\xff")]
            blob, back = evaluate(items)
            assert back == items
            with pytest.raises(ValueError):
                unpack_frames(blob[:-1])
            with pytest.raises(ValueError):
                decode_varint(b"\\x80" * 11, 0)
        """,
    ),
    # 11. Lazy Segment Tree (Range Add, Range Sum & Range Min)
    _mk(
        "seg_tree_lazy_add",
        "Implement a Lazy Segment Tree supporting O(log N) range addition, range sum, and range minimum.",
        """
        # Lazy Segment Tree
        Implement `LazySegTree(values)` in `src/core.py` and `evaluate(values, ops)` in `src/api.py`.
        Indices are 0-based inclusive `[l, r]`.
        Ops:
        - `("add", l, r, delta)` -> add `delta` to `a[l..r]`, returns None
        - `("sum", l, r)` -> sum of `a[l..r]`
        - `("min", l, r)` -> minimum of `a[l..r]`
        Raise ValueError on invalid range (`l < 0 or r >= n or l > r`).
        Must handle N=20000 and 10000 ops within 1 second (no O(N) per op!).
        """,
        """
        class LazySegTree:
            def __init__(self, values):
                self.a = list(values)
            def range_add(self, l, r, d):
                pass
        """,
        """
        from core import LazySegTree
        def evaluate(values, ops):
            return []
        """,
        """
        class LazySegTree:
            def __init__(self, values):
                self.n = len(values)
                if self.n == 0:
                    raise ValueError("empty array")
                size = 1
                while size < self.n:
                    size <<= 1
                self.size = size
                self.sum_t = [0] * (2 * size)
                self.min_t = [10**30] * (2 * size)
                self.lazy = [0] * (2 * size)
                self.span = [0] * (2 * size)
                for i in range(self.n):
                    self.sum_t[size + i] = values[i]
                    self.min_t[size + i] = values[i]
                    self.span[size + i] = 1
                for i in range(size - 1, 0, -1):
                    self.sum_t[i] = self.sum_t[2 * i] + self.sum_t[2 * i + 1]
                    self.min_t[i] = min(self.min_t[2 * i], self.min_t[2 * i + 1])
                    self.span[i] = self.span[2 * i] + self.span[2 * i + 1]

            def _chk(self, l: int, r: int):
                if l < 0 or r >= self.n or l > r:
                    raise ValueError("invalid range")

            def _apply(self, idx: int, delta: int):
                self.sum_t[idx] += delta * self.span[idx]
                self.min_t[idx] += delta
                if idx < self.size:
                    self.lazy[idx] += delta

            def _push(self, idx: int):
                d = self.lazy[idx]
                if d:
                    self._apply(2 * idx, d)
                    self._apply(2 * idx + 1, d)
                    self.lazy[idx] = 0

            def range_add(self, ql: int, qr: int, delta: int):
                self._chk(ql, qr)
                def _rec(idx, l, r):
                    if ql <= l and r <= qr:
                        self._apply(idx, delta)
                        return
                    self._push(idx)
                    mid = (l + r) // 2
                    if ql <= mid:
                        _rec(2 * idx, l, mid)
                    if qr > mid:
                        _rec(2 * idx + 1, mid + 1, r)
                    self.sum_t[idx] = self.sum_t[2 * idx] + self.sum_t[2 * idx + 1]
                    self.min_t[idx] = min(self.min_t[2 * idx], self.min_t[2 * idx + 1])
                _rec(1, 0, self.size - 1)

            def range_sum(self, ql: int, qr: int) -> int:
                self._chk(ql, qr)
                def _rec(idx, l, r):
                    if ql <= l and r <= qr:
                        return self.sum_t[idx]
                    self._push(idx)
                    mid = (l + r) // 2
                    s = 0
                    if ql <= mid:
                        s += _rec(2 * idx, l, mid)
                    if qr > mid:
                        s += _rec(2 * idx + 1, mid + 1, r)
                    return s
                return _rec(1, 0, self.size - 1)

            def range_min(self, ql: int, qr: int) -> int:
                self._chk(ql, qr)
                def _rec(idx, l, r):
                    if ql <= l and r <= qr:
                        return self.min_t[idx]
                    self._push(idx)
                    mid = (l + r) // 2
                    res = 10**30
                    if ql <= mid:
                        res = min(res, _rec(2 * idx, l, mid))
                    if qr > mid:
                        res = min(res, _rec(2 * idx + 1, mid + 1, r))
                    return res
                return _rec(1, 0, self.size - 1)
        """,
        """
        from core import LazySegTree

        def evaluate(values, ops):
            st = LazySegTree(values)
            out = []
            for op in ops:
                k = op[0]
                if k == "add":
                    st.range_add(op[1], op[2], op[3])
                    out.append(None)
                elif k == "sum":
                    out.append(st.range_sum(op[1], op[2]))
                elif k == "min":
                    out.append(st.range_min(op[1], op[2]))
                else:
                    raise ValueError(k)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [("add", 1, 3, 5), ("sum", 0, 4), ("min", 1, 4), ("add", 0, 2, -10), ("min", 0, 4)]
            assert evaluate([1, 2, 3, 4, 5], ops) == [None, 30, 5, None, -9]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            vals = list(range(1, 2001))
            ops = [("add", 100, 1900, 7), ("add", 500, 1500, -10), ("sum", 0, 1999), ("min", 500, 1500)]
            s = sum(vals) + 1801 * 7 - 1001 * 10
            assert evaluate(vals, ops) == [None, None, s, 501 - 3]
            with pytest.raises(ValueError):
                evaluate([1, 2], [("sum", 1, 0)])
        """,
    ),
    # 12. Critical Path & Priority Topological Scheduler
    _mk(
        "topo_kahn_priority",
        "Compute both priority-ordered topological schedule and exact critical-path makespan on a weighted DAG.",
        """
        # Critical-Path Priority DAG
        Implement `analyze_dag(tasks, edges)` in `src/core.py` and `evaluate(tasks, edges)` in `src/api.py`.
        - `tasks`: dict `{task_id: (duration: int, priority: int)}` (higher priority first, tie-break by lexicographically smaller `task_id`).
        - `edges`: list of `(prereq, dependent)`.
        Returns `{"cycle": True}` if any cycle exists, else `{"cycle": False, "order": [...], "makespan": int, "earliest_start": {id: int}}`.
        Raise ValueError on negative duration or edge referencing unknown task.
        """,
        """
        def analyze_dag(tasks, edges):
            return {"cycle": True}
        """,
        """
        from core import analyze_dag
        def evaluate(tasks, edges):
            return analyze_dag(tasks, edges)
        """,
        """
        import heapq

        def analyze_dag(tasks: dict, edges: list):
            for tid, (dur, _prio) in tasks.items():
                if dur < 0:
                    raise ValueError("negative duration")
            adj = {t: [] for t in tasks}
            indeg = {t: 0 for t in tasks}
            for u, v in edges:
                if u not in tasks or v not in tasks:
                    raise ValueError("unknown task in edge")
                adj[u].append(v)
                indeg[v] += 1
            heap = [(-tasks[t][1], t) for t, d in indeg.items() if d == 0]
            heapq.heapify(heap)
            order = []
            est = {t: 0 for t in tasks}
            while heap:
                _, u = heapq.heappop(heap)
                order.append(u)
                finish_u = est[u] + tasks[u][0]
                for v in adj[u]:
                    if finish_u > est[v]:
                        est[v] = finish_u
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(heap, (-tasks[v][1], v))
            if len(order) != len(tasks):
                return {"cycle": True}
            makespan = max((est[t] + tasks[t][0] for t in tasks), default=0)
            return {"cycle": False, "order": order, "makespan": makespan, "earliest_start": est}
        """,
        """
        from core import analyze_dag

        def evaluate(tasks, edges):
            return analyze_dag(tasks, edges)
        """,
        """
        from api import evaluate
        def test_public():
            tasks = {"A": (3, 1), "B": (5, 2), "C": (2, 1)}
            res = evaluate(tasks, [("A", "C"), ("B", "C")])
            assert res == {"cycle": False, "order": ["B", "A", "C"], "makespan": 7, "earliest_start": {"A": 0, "B": 0, "C": 5}}
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            tasks = {"x": (2, 5), "y": (2, 5), "z": (4, 1)}
            res = evaluate(tasks, [("x", "z"), ("y", "z")])
            assert res["order"] == ["x", "y", "z"] and res["makespan"] == 6
            assert evaluate({"a": (1, 1), "b": (1, 1)}, [("a", "b"), ("b", "a")]) == {"cycle": True}
            assert evaluate({}, []) == {"cycle": False, "order": [], "makespan": 0, "earliest_start": {}}
            with pytest.raises(ValueError):
                evaluate({"a": (-1, 0)}, [])
        """,
    ),
    # 13. Pratt Expression Parser (Exact Integer Arithmetic)
    _mk(
        "expr_pratt_parser",
        "Implement a Pratt expression parser supporting unary +/-, right-associative ^, *, //, %, +, -, parentheses, and variables.",
        """
        # Exact Integer Pratt Parser
        Implement `eval_expr(expr, env)` in `src/core.py` and `evaluate(expr, env)` in `src/api.py`.
        Precedence (lowest to highest):
        1. `+`, `-` (left-associative)
        2. `*`, `//`, `%` (left-associative; Python integer floor div/mod; div by 0 raises ZeroDivisionError)
        3. unary `+`, `-` (binds tighter than `*` but looser than `^`: `-2^2 == -4`, `2^-1` raises ValueError for negative exponent!)
        4. `^` (right-associative: `2^3^2 == 512`)
        5. literals, identifiers (looked up in `env`), `(expr)`
        Raise ValueError on syntax error, unknown identifier, or negative exponent.
        """,
        """
        def eval_expr(expr: str, env: dict) -> int:
            return 0
        """,
        """
        from core import eval_expr
        def evaluate(expr: str, env: dict) -> int:
            return eval_expr(expr, env)
        """,
        """
        def _tokenize(s: str):
            toks = []
            i, n = 0, len(s)
            while i < n:
                ch = s[i]
                if ch.isspace():
                    i += 1
                elif ch.isdigit():
                    j = i
                    while j < n and s[j].isdigit():
                        j += 1
                    toks.append(("NUM", int(s[i:j])))
                    i = j
                elif ch.isalpha() or ch == "_":
                    j = i
                    while j < n and (s[j].isalnum() or s[j] == "_"):
                        j += 1
                    toks.append(("ID", s[i:j]))
                    i = j
                elif s[i:i + 2] == "//":
                    toks.append(("OP", "//"))
                    i += 2
                elif ch in "+-*^%()":
                    toks.append(("OP", ch))
                    i += 1
                else:
                    raise ValueError(f"unexpected char: {ch}")
            toks.append(("EOF", ""))
            return toks

        class _Parser:
            def __init__(self, toks, env):
                self.toks = toks
                self.env = env
                self.pos = 0

            def peek(self):
                return self.toks[self.pos]

            def take(self):
                t = self.toks[self.pos]
                self.pos += 1
                return t

            def parse_add(self) -> int:
                v = self.parse_mul()
                while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
                    op = self.take()[1]
                    rhs = self.parse_mul()
                    v = v + rhs if op == "+" else v - rhs
                return v

            def parse_mul(self) -> int:
                v = self.parse_unary()
                while self.peek()[0] == "OP" and self.peek()[1] in ("*", "//", "%"):
                    op = self.take()[1]
                    rhs = self.parse_unary()
                    if op == "*":
                        v *= rhs
                    elif op == "//":
                        v //= rhs
                    else:
                        v %= rhs
                return v

            def parse_unary(self) -> int:
                if self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
                    op = self.take()[1]
                    val = self.parse_unary()
                    return val if op == "+" else -val
                return self.parse_pow()

            def parse_pow(self) -> int:
                base = self.parse_atom()
                if self.peek() == ("OP", "^"):
                    self.take()
                    exp = self.parse_unary()
                    if exp < 0:
                        raise ValueError("negative exponent")
                    return base ** exp
                return base

            def parse_atom(self) -> int:
                kind, val = self.take()
                if kind == "NUM":
                    return val
                if kind == "ID":
                    if val not in self.env:
                        raise ValueError(f"unknown var: {val}")
                    return int(self.env[val])
                if (kind, val) == ("OP", "("):
                    inner = self.parse_add()
                    if self.take() != ("OP", ")"):
                        raise ValueError("missing ')'")
                    return inner
                raise ValueError(f"unexpected token: {(kind, val)}")

        def eval_expr(expr: str, env: dict) -> int:
            p = _Parser(_tokenize(expr), env)
            res = p.parse_add()
            if p.peek()[0] != "EOF":
                raise ValueError("trailing tokens")
            return res
        """,
        """
        from core import eval_expr

        def evaluate(expr: str, env: dict) -> int:
            return eval_expr(expr, env)
        """,
        """
        from api import evaluate
        def test_public():
            assert evaluate("-2^3^2 + x * (4 + 1)", {"x": 10}) == -462
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            assert evaluate("2^3^2", {}) == 512
            assert evaluate("--3 + +4 * 5 // 2", {}) == 13
            assert evaluate("(-2)^4 - 2^4", {}) == 0
            with pytest.raises(ValueError):
                evaluate("2^-1", {})
            with pytest.raises(ValueError):
                evaluate("1 + * 2", {})
            with pytest.raises(ZeroDivisionError):
                evaluate("10 // 0", {})
        """,
    ),
    # 14. Exact Rational Token Bucket Rate Limiter
    _mk(
        "token_bucket_limiter",
        "Implement a multi-key token bucket rate limiter using exact rational arithmetic (no float drift).",
        """
        # Exact Token Bucket Rate Limiter
        Implement `TokenBucketLimiter(capacity, refill_num, refill_den)` in `src/core.py` and `evaluate(capacity, refill_num, refill_den, events)` in `src/api.py`.
        - Each key starts full (`capacity` tokens) at its first seen timestamp.
        - Refill rate is `Fraction(refill_num, refill_den)` tokens per unit time.
        - Event `(key, timestamp, cost)`: refill bucket by `(timestamp - last_ts) * rate`, capped at `capacity`.
          If `tokens >= cost`, deduct `cost` and append `True`; else do NOT deduct and append `False`.
        - Timestamps per key must be non-decreasing (raise ValueError if timestamp moves backward).
        - Raise ValueError if `capacity <= 0`, `refill_num < 0`, `refill_den <= 0`, or `cost < 0`.
        """,
        """
        class TokenBucketLimiter:
            def __init__(self, capacity, refill_num, refill_den):
                pass
            def allow(self, key, ts, cost):
                return False
        """,
        """
        from core import TokenBucketLimiter
        def evaluate(capacity, refill_num, refill_den, events):
            return []
        """,
        """
        from fractions import Fraction

        class TokenBucketLimiter:
            def __init__(self, capacity: int, refill_num: int, refill_den: int):
                if capacity <= 0 or refill_num < 0 or refill_den <= 0:
                    raise ValueError("invalid limiter config")
                self.capacity = Fraction(capacity)
                self.rate = Fraction(refill_num, refill_den)
                self._state: dict[str, tuple[Fraction, int]] = {}

            def allow(self, key: str, ts: int, cost: int) -> bool:
                if cost < 0:
                    raise ValueError("negative cost")
                c = Fraction(cost)
                if key not in self._state:
                    tokens = self.capacity
                    last_ts = ts
                else:
                    tokens, last_ts = self._state[key]
                    if ts < last_ts:
                        raise ValueError("non-monotonic timestamp")
                    tokens = min(self.capacity, tokens + (ts - last_ts) * self.rate)
                    last_ts = ts
                if tokens >= c:
                    self._state[key] = (tokens - c, last_ts)
                    return True
                self._state[key] = (tokens, last_ts)
                return False
        """,
        """
        from core import TokenBucketLimiter

        def evaluate(capacity, refill_num, refill_den, events):
            lim = TokenBucketLimiter(capacity, refill_num, refill_den)
            return [lim.allow(k, ts, cost) for k, ts, cost in events]
        """,
        """
        from api import evaluate
        def test_public():
            # 1/3 token per tick; after 3 ticks exactly 1 token refilled (no float rounding loss!)
            ev = [("u1", 0, 2), ("u1", 1, 1), ("u1", 3, 1)]
            assert evaluate(2, 1, 3, ev) == [True, False, True]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            # 1/7 token per tick * 7 ticks = exact 1 token
            ev = [("a", 0, 3), ("a", 6, 1), ("a", 7, 1), ("b", 5, 3), ("a", 100, 3), ("a", 100, 1)]
            assert evaluate(3, 1, 7, ev) == [True, False, True, True, True, False]
            with pytest.raises(ValueError):
                evaluate(2, 1, 1, [("a", 5, 1), ("a", 4, 1)])
        """,
    ),
    # 15. Counting Bloom Filter
    _mk(
        "bloom_counting_filter",
        "Implement a deterministic Counting Bloom Filter with SHA-256 double hashing and underflow-safe deletion.",
        """
        # Counting Bloom Filter
        Implement `CountingBloom(m, k)` in `src/core.py` and `evaluate(m, k, ops)` in `src/api.py`.
        - `m > 0` counters (initialized to 0), `k > 0` hash indices per key derived deterministically via double hashing from SHA-256(key.encode("utf-8")):
          `h1 = int.from_bytes(digest[:8], "big")`, `h2 = int.from_bytes(digest[8:16], "big") | 1`, `idx(i) = (h1 + i * h2) % m` for `i in range(k)`.
        - Ops:
          - `("add", key)` -> increment each distinct index in `idx(0..k-1)` by 1; returns None.
          - `("contains", key)` -> returns bool (all `idx(0..k-1)` have counter > 0).
          - `("remove", key)` -> ONLY if `contains(key)` is True, decrement each distinct index by 1 and return True; else no-op and return False.
        """,
        """
        class CountingBloom:
            def __init__(self, m, k):
                self.m = m
                self.k = k
        """,
        """
        from core import CountingBloom
        def evaluate(m, k, ops):
            return []
        """,
        """
        import hashlib

        class CountingBloom:
            def __init__(self, m: int, k: int):
                if m <= 0 or k <= 0:
                    raise ValueError("m and k must be > 0")
                self.m = m
                self.k = k
                self.counts = [0] * m

            def _indices(self, key: str) -> list[int]:
                dig = hashlib.sha256(key.encode("utf-8")).digest()
                h1 = int.from_bytes(dig[:8], "big")
                h2 = int.from_bytes(dig[8:16], "big") | 1
                seen = set()
                out = []
                for i in range(self.k):
                    idx = (h1 + i * h2) % self.m
                    if idx not in seen:
                        seen.add(idx)
                        out.append(idx)
                return out

            def add(self, key: str) -> None:
                for idx in self._indices(key):
                    self.counts[idx] += 1

            def contains(self, key: str) -> bool:
                return all(self.counts[idx] > 0 for idx in self._indices(key))

            def remove(self, key: str) -> bool:
                idxs = self._indices(key)
                if not all(self.counts[idx] > 0 for idx in idxs):
                    return False
                for idx in idxs:
                    self.counts[idx] -= 1
                return True
        """,
        """
        from core import CountingBloom

        def evaluate(m, k, ops):
            bf = CountingBloom(m, k)
            out = []
            for op in ops:
                kind, key = op[0], op[1]
                if kind == "add":
                    bf.add(key)
                    out.append(None)
                elif kind == "contains":
                    out.append(bf.contains(key))
                elif kind == "remove":
                    out.append(bf.remove(key))
                else:
                    raise ValueError(kind)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [("add", "alpha"), ("contains", "alpha"), ("remove", "alpha"), ("contains", "alpha"), ("remove", "alpha")]
            assert evaluate(64, 3, ops) == [None, True, True, False, False]
        """,
        """
        from api import evaluate
        def test_hidden():
            ops = [
                ("add", "x"), ("add", "x"), ("add", "y"),
                ("remove", "x"), ("contains", "x"), ("contains", "y"),
                ("remove", "x"), ("contains", "x"), ("contains", "y"),
                ("remove", "never_added")
            ]
            assert evaluate(256, 4, ops) == [None, None, None, True, True, True, True, False, True, False]
        """,
    ),
    # 16. IPv4 CIDR Longest-Prefix-Match ACL Engine
    _mk(
        "bitmask_acl_engine",
        "Implement an IPv4 CIDR Longest-Prefix-Match routing/ACL engine with priority tie-breaking.",
        """
        # CIDR Longest-Prefix-Match ACL
        Implement `CIDRRouter(rules)` in `src/core.py` and `evaluate(rules, queries)` in `src/api.py`.
        - Each rule is `(cidr_str, priority: int, action: str)`, e.g. `("10.0.0.0/8", 10, "allow")`.
        - For each IPv4 query string, pick matching rule with:
          1. Longest prefix length (`/32` beats `/24` beats `/0`)
          2. Higher `priority` on equal prefix length
          3. Earlier rule index in `rules` on full tie
        - Return `"default"` if no rule matches.
        - Validate IPv4 octets (`0..255`, no non-digits) and prefix (`0..32`); raise ValueError if invalid.
        """,
        """
        class CIDRRouter:
            def __init__(self, rules):
                self.rules = rules
            def lookup(self, ip: str) -> str:
                return "default"
        """,
        """
        from core import CIDRRouter
        def evaluate(rules, queries):
            return ["default" for _ in queries]
        """,
        """
        def _ip_to_int(ip: str) -> int:
            parts = ip.split(".")
            if len(parts) != 4:
                raise ValueError(f"invalid ipv4: {ip}")
            val = 0
            for p in parts:
                if not p.isdigit():
                    raise ValueError(f"invalid octet: {p}")
                o = int(p)
                if not (0 <= o <= 255):
                    raise ValueError(f"octet out of range: {o}")
                val = (val << 8) | o
            return val

        class CIDRRouter:
            def __init__(self, rules):
                self.parsed = []
                for idx, (cidr, prio, action) in enumerate(rules):
                    if "/" not in cidr:
                        raise ValueError("missing prefix")
                    ip_s, pfx_s = cidr.split("/", 1)
                    if not pfx_s.isdigit():
                        raise ValueError("invalid prefix")
                    pfx = int(pfx_s)
                    if not (0 <= pfx <= 32):
                        raise ValueError("prefix out of range")
                    mask = 0 if pfx == 0 else ((0xFFFFFFFF << (32 - pfx)) & 0xFFFFFFFF)
                    net = _ip_to_int(ip_s) & mask
                    self.parsed.append((pfx, int(prio), -idx, net, mask, action))
                self.parsed.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)

            def lookup(self, ip: str) -> str:
                addr = _ip_to_int(ip)
                for _pfx, _prio, _neg_i, net, mask, action in self.parsed:
                    if (addr & mask) == net:
                        return action
                return "default"
        """,
        """
        from core import CIDRRouter

        def evaluate(rules, queries):
            router = CIDRRouter(rules)
            return [router.lookup(q) for q in queries]
        """,
        """
        from api import evaluate
        def test_public():
            rules = [("0.0.0.0/0", 1, "deny"), ("10.0.0.0/8", 1, "allow"), ("10.1.2.3/32", 1, "quarantine")]
            assert evaluate(rules, ["10.1.2.3", "10.9.9.9", "8.8.8.8"]) == ["quarantine", "allow", "deny"]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            rules = [("192.168.1.5/24", 1, "low"), ("192.168.1.0/24", 5, "high"), ("192.168.1.0/24", 5, "later")]
            assert evaluate(rules, ["192.168.1.99", "192.168.2.1"]) == ["high", "default"]
            with pytest.raises(ValueError):
                evaluate([("256.0.0.0/8", 1, "x")], [])
            with pytest.raises(ValueError):
                evaluate([("1.2.3.4/33", 1, "x")], [])
        """,
    ),
    # 17. 2D Fenwick Tree
    _mk(
        "fenwick_2d_sum",
        "Implement a 2D Fenwick Tree (Binary Indexed Tree) for point updates and submatrix sums.",
        """
        # 2D Fenwick Tree
        Implement `Fenwick2D(rows, cols)` in `src/core.py` and `evaluate(rows, cols, ops)` in `src/api.py`.
        0-based coordinates.
        Ops:
        - `("add", r, c, delta)` -> adds `delta` to `(r, c)`, returns None
        - `("set", r, c, val)` -> sets `(r, c)` to `val`, returns None
        - `("sum", r1, c1, r2, c2)` -> inclusive submatrix sum `[r1..r2] x [c1..c2]`
        Raise ValueError on invalid coordinates (`r1 > r2`, `c1 > c2`, or out of bounds).
        """,
        """
        class Fenwick2D:
            def __init__(self, rows, cols):
                self.rows = rows
                self.cols = cols
        """,
        """
        from core import Fenwick2D
        def evaluate(rows, cols, ops):
            return []
        """,
        """
        class Fenwick2D:
            def __init__(self, rows: int, cols: int):
                if rows <= 0 or cols <= 0:
                    raise ValueError("dimensions must be > 0")
                self.rows = rows
                self.cols = cols
                self.bit = [[0] * (cols + 1) for _ in range(rows + 1)]
                self.grid = [[0] * cols for _ in range(rows)]

            def _chk(self, r: int, c: int):
                if not (0 <= r < self.rows and 0 <= c < self.cols):
                    raise ValueError("coordinate out of range")

            def add(self, r: int, c: int, delta: int):
                self._chk(r, c)
                self.grid[r][c] += delta
                i = r + 1
                while i <= self.rows:
                    row = self.bit[i]
                    j = c + 1
                    while j <= self.cols:
                        row[j] += delta
                        j += j & -j
                    i += i & -i

            def set_val(self, r: int, c: int, val: int):
                self._chk(r, c)
                self.add(r, c, val - self.grid[r][c])

            def _prefix(self, r: int, c: int) -> int:
                if r < 0 or c < 0:
                    return 0
                s = 0
                i = r + 1
                while i > 0:
                    row = self.bit[i]
                    j = c + 1
                    while j > 0:
                        s += row[j]
                        j -= j & -j
                    i -= i & -i
                return s

            def rect_sum(self, r1: int, c1: int, r2: int, c2: int) -> int:
                self._chk(r1, c1)
                self._chk(r2, c2)
                if r1 > r2 or c1 > c2:
                    raise ValueError("inverted rectangle")
                return (
                    self._prefix(r2, c2)
                    - self._prefix(r1 - 1, c2)
                    - self._prefix(r2, c1 - 1)
                    + self._prefix(r1 - 1, c1 - 1)
                )
        """,
        """
        from core import Fenwick2D

        def evaluate(rows, cols, ops):
            ft = Fenwick2D(rows, cols)
            out = []
            for op in ops:
                k = op[0]
                if k == "add":
                    ft.add(op[1], op[2], op[3])
                    out.append(None)
                elif k == "set":
                    ft.set_val(op[1], op[2], op[3])
                    out.append(None)
                elif k == "sum":
                    out.append(ft.rect_sum(op[1], op[2], op[3], op[4]))
                else:
                    raise ValueError(k)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [("add", 0, 0, 5), ("add", 1, 2, 3), ("set", 0, 0, 2), ("sum", 0, 0, 1, 2)]
            assert evaluate(3, 3, ops) == [None, None, None, 5]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            ops = [
                ("add", 0, 1, 10), ("add", 2, 3, -4), ("add", 1, 2, 7),
                ("sum", 0, 1, 2, 3), ("sum", 1, 2, 2, 3), ("set", 2, 3, 6), ("sum", 0, 0, 3, 3)
            ]
            assert evaluate(4, 4, ops) == [None, None, None, 13, 3, None, 23]
            with pytest.raises(ValueError):
                evaluate(2, 2, [("sum", 1, 0, 0, 1)])
        """,
    ),
    # 18. Deterministic Binary Archive with CRC32 & Path-Traversal Guard
    _mk(
        "tar_like_archive",
        "Implement a deterministic binary archive packer/unpacker with CRC32 verification and path traversal rejection.",
        """
        # Safe Binary Archive
        Implement `pack_archive(files)` and `unpack_archive(blob)` in `src/core.py`,
        and `evaluate(files)` in `src/api.py` returning `(blob, unpacked_dict)`.
        Rules:
        - `files` is `dict[str, bytes]`; pack entries in sorted path order.
        - Reject unsafe paths (empty, leading `/`, `\\`, `..` path segment, duplicate normalized path) with `ValueError`.
        - Format: magic `b"SARC1"` + `uint32(count)` + for each entry: `uint16(len(path_utf8)) + path_utf8 + uint32(len(data)) + uint32(crc32(data)) + data` (big-endian).
        - `unpack_archive` verifies magic, exact byte length (no trailing junk), safe paths, no duplicates, and CRC32 per entry.
        """,
        """
        def pack_archive(files):
            return b""
        def unpack_archive(blob):
            return {}
        """,
        """
        from core import pack_archive, unpack_archive
        def evaluate(files):
            b = pack_archive(files)
            return b, unpack_archive(b)
        """,
        """
        import struct
        import zlib

        MAGIC = b"SARC1"

        def _validate_path(path: str) -> bytes:
            if not path or path.startswith("/") or "\\\\" in path or "\\x00" in path:
                raise ValueError(f"unsafe path: {path!r}")
            parts = path.split("/")
            if any(p in ("", ".", "..") for p in parts):
                raise ValueError(f"unsafe path segment: {path!r}")
            enc = path.encode("utf-8")
            if len(enc) > 65535:
                raise ValueError("path too long")
            return enc

        def pack_archive(files: dict[str, bytes]) -> bytes:
            items = []
            for p in sorted(files):
                pe = _validate_path(p)
                data = files[p]
                if not isinstance(data, (bytes, bytearray)):
                    raise ValueError("content must be bytes")
                items.append((pe, bytes(data)))
            out = bytearray(MAGIC)
            out.extend(struct.pack(">I", len(items)))
            for pe, data in items:
                crc = zlib.crc32(data) & 0xFFFFFFFF
                out.extend(struct.pack(">H", len(pe)))
                out.extend(pe)
                out.extend(struct.pack(">II", len(data), crc))
                out.extend(data)
            return bytes(out)

        def unpack_archive(blob: bytes) -> dict[str, bytes]:
            if len(blob) < 9 or blob[:5] != MAGIC:
                raise ValueError("bad magic")
            (count,) = struct.unpack(">I", blob[5:9])
            pos = 9
            n = len(blob)
            out: dict[str, bytes] = {}
            for _ in range(count):
                if pos + 2 > n:
                    raise ValueError("truncated path len")
                (plen,) = struct.unpack(">H", blob[pos:pos + 2])
                pos += 2
                if pos + plen + 8 > n:
                    raise ValueError("truncated header")
                path = blob[pos:pos + plen].decode("utf-8")
                _validate_path(path)
                if path in out:
                    raise ValueError("duplicate path")
                pos += plen
                dlen, expected_crc = struct.unpack(">II", blob[pos:pos + 8])
                pos += 8
                if pos + dlen > n:
                    raise ValueError("truncated data")
                data = blob[pos:pos + dlen]
                pos += dlen
                if (zlib.crc32(data) & 0xFFFFFFFF) != expected_crc:
                    raise ValueError("crc32 mismatch")
                out[path] = bytes(data)
            if pos != n:
                raise ValueError("trailing bytes in archive")
            return out
        """,
        """
        from core import pack_archive, unpack_archive

        def evaluate(files):
            blob = pack_archive(files)
            return blob, unpack_archive(blob)
        """,
        """
        from api import evaluate
        def test_public():
            files = {"b/two.txt": b"22", "a.txt": b"hello"}
            blob, back = evaluate(files)
            assert back == files and blob.startswith(b"SARC1")
        """,
        """
        import pytest
        from api import evaluate
        from core import unpack_archive
        def test_hidden():
            files = {"dir/sub/f.bin": b"\\x00\\x01\\xff", "empty": b""}
            blob, back = evaluate(files)
            assert back == files
            # Corrupt last byte -> CRC error
            bad = bytearray(blob)
            bad[-1] ^= 0xFF
            with pytest.raises(ValueError):
                unpack_archive(bytes(bad))
            with pytest.raises(ValueError):
                evaluate({"../outside/file.txt": b"x"})
            with pytest.raises(ValueError):
                evaluate({"/abs": b"x"})
        """,
    ),
    # 19. Snapshot-Isolation MVCC KV Store
    _mk(
        "mvcc_kv_store",
        "Implement a Snapshot-Isolation MVCC key-value store with first-committer-wins conflict detection.",
        """
        # MVCC Snapshot-Isolation Store
        Implement `MVCCStore` in `src/core.py` and `evaluate(ops)` in `src/api.py`.
        Ops:
        - `("begin",)` -> starts txn at current commit_ts, returns `tx_id` (1, 2, ...).
        - `("get", tx, key)` -> returns uncommitted write in `tx` if any (None if deleted in `tx`), else latest committed value with `commit_ts <= tx.start_ts` (or None).
        - `("put", tx, key, val)` -> buffers write in `tx`, returns None.
        - `("delete", tx, key)` -> buffers tombstone in `tx`, returns None.
        - `("abort", tx)` -> aborts `tx`, returns True.
        - `("commit", tx)` -> First-Committer-Wins: if any key written/deleted by `tx` has a committed version with `commit_ts > tx.start_ts`, abort `tx` and return `False`; else increment global `commit_ts`, install all writes at new `commit_ts`, return `True`.
        Using a closed/unknown `tx` raises `ValueError`.
        """,
        """
        class MVCCStore:
            def __init__(self):
                self.data = {}
            def begin(self):
                return 1
        """,
        """
        from core import MVCCStore
        def evaluate(ops):
            return []
        """,
        """
        _TOMBSTONE = object()

        class MVCCStore:
            def __init__(self):
                self.clock = 0
                self.next_tx = 1
                self.versions: dict[str, list[tuple[int, object]]] = {}
                self.active: dict[int, tuple[int, dict[str, object]]] = {}

            def begin(self) -> int:
                tid = self.next_tx
                self.next_tx += 1
                self.active[tid] = (self.clock, {})
                return tid

            def _txn(self, tid: int):
                if tid not in self.active:
                    raise ValueError(f"inactive or unknown tx: {tid}")
                return self.active[tid]

            def put(self, tid: int, key: str, val) -> None:
                _, buf = self._txn(tid)
                buf[key] = val

            def delete(self, tid: int, key: str) -> None:
                _, buf = self._txn(tid)
                buf[key] = _TOMBSTONE

            def get(self, tid: int, key: str):
                start_ts, buf = self._txn(tid)
                if key in buf:
                    return None if buf[key] is _TOMBSTONE else buf[key]
                hist = self.versions.get(key)
                if not hist:
                    return None
                for ts, val in reversed(hist):
                    if ts <= start_ts:
                        return None if val is _TOMBSTONE else val
                return None

            def abort(self, tid: int) -> bool:
                self._txn(tid)
                del self.active[tid]
                return True

            def commit(self, tid: int) -> bool:
                start_ts, buf = self._txn(tid)
                for key in buf:
                    hist = self.versions.get(key)
                    if hist and hist[-1][0] > start_ts:
                        del self.active[tid]
                        return False
                if buf:
                    self.clock += 1
                    for key, val in buf.items():
                        self.versions.setdefault(key, []).append((self.clock, val))
                del self.active[tid]
                return True
        """,
        """
        from core import MVCCStore

        def evaluate(ops):
            st = MVCCStore()
            out = []
            for op in ops:
                k = op[0]
                if k == "begin":
                    out.append(st.begin())
                elif k == "put":
                    st.put(op[1], op[2], op[3])
                    out.append(None)
                elif k == "delete":
                    st.delete(op[1], op[2])
                    out.append(None)
                elif k == "get":
                    out.append(st.get(op[1], op[2]))
                elif k == "abort":
                    out.append(st.abort(op[1]))
                elif k == "commit":
                    out.append(st.commit(op[1]))
                else:
                    raise ValueError(k)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [
                ("begin",), ("put", 1, "x", 10), ("commit", 1),
                ("begin",), ("begin",), ("put", 2, "x", 20), ("commit", 2),
                ("get", 3, "x"), ("put", 3, "x", 30), ("commit", 3),
            ]
            assert evaluate(ops) == [1, None, True, 2, 3, None, True, 10, None, False]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            ops = [
                ("begin",), ("put", 1, "a", 1), ("put", 1, "b", 2), ("commit", 1),
                ("begin",), ("begin",),
                ("delete", 2, "a"), ("get", 2, "a"), ("commit", 2),
                ("get", 3, "a"), ("put", 3, "b", 99), ("commit", 3),  # disjoint keys -> commit succeeds!
                ("begin",), ("get", 4, "a"), ("get", 4, "b"), ("commit", 4)
            ]
            assert evaluate(ops) == [
                1, None, None, True, 2, 3, None, None, True, 1, None, True, 4, None, 99, True
            ]
            with pytest.raises(ValueError):
                evaluate([("begin",), ("abort", 1), ("get", 1, "a")])
        """,
    ),
    # 20. Weighted Grid with One-Way Portals & Lexicographic Tie-Break
    _mk(
        "astar_portal_grid",
        "Find shortest path on a weighted grid with obstacles and one-way portals, breaking ties lexicographically.",
        """
        # Weighted Portal Grid
        Implement `shortest_grid_path(grid, portals, start, goal)` in `src/core.py` and `evaluate(grid, portals, start, goal)` in `src/api.py`.
        - `grid`: 2D list of ints; `-1` is blocked, `>= 0` is cost to enter that cell (start cell entry cost is 0).
        - 4-directional movement (up/down/left/right) costs `grid[nr][nc]`.
        - `portals`: dict `{(r, c): [(tr, tc, cost), ...]}` of one-way teleports (`cost >= 0`, target must be in bounds and not `-1`).
        - Return `(min_cost, path_list_of_tuples)` or `None` if unreachable.
        - Among equal-cost optimal paths, return the lexicographically smallest path (comparing coordinate tuples).
        """,
        """
        def shortest_grid_path(grid, portals, start, goal):
            return None
        """,
        """
        from core import shortest_grid_path
        def evaluate(grid, portals, start, goal):
            return shortest_grid_path(grid, portals, start, goal)
        """,
        """
        import heapq

        def shortest_grid_path(grid, portals, start, goal):
            if not grid or not grid[0]:
                return None
            R, C = len(grid), len(grid[0])
            sr, sc = start
            gr, gc = goal
            if not (0 <= sr < R and 0 <= sc < C and 0 <= gr < R and 0 <= gc < C):
                return None
            if grid[sr][sc] < 0 or grid[gr][gc] < 0:
                return None
            pq = [(0, (start,), start)]
            best: dict[tuple[int, int], tuple[int, tuple]] = {start: (0, (start,))}
            while pq:
                cost, path, (r, c) = heapq.heappop(pq)
                if best.get((r, c)) != (cost, path):
                    continue
                if (r, c) == goal:
                    return cost, list(path)
                neighbors = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] >= 0:
                        neighbors.append(((nr, nc), grid[nr][nc]))
                for tr, tc, pcost in portals.get((r, c), ()):
                    if 0 <= tr < R and 0 <= tc < C and grid[tr][tc] >= 0 and pcost >= 0:
                        neighbors.append(((tr, tc), pcost))
                for nxt, step_c in neighbors:
                    ncost = cost + step_c
                    npath = path + (nxt,)
                    prev = best.get(nxt)
                    if prev is None or (ncost, npath) < prev:
                        best[nxt] = (ncost, npath)
                        heapq.heappush(pq, (ncost, npath, nxt))
            return None
        """,
        """
        from core import shortest_grid_path

        def evaluate(grid, portals, start, goal):
            return shortest_grid_path(grid, portals, start, goal)
        """,
        """
        from api import evaluate
        def test_public():
            grid = [[1, 5, 1], [1, -1, 1], [1, 1, 1]]
            portals = {(0, 0): [(0, 2, 2)]}
            assert evaluate(grid, portals, (0, 0), (2, 2)) == (4, [(0, 0), (0, 2), (1, 2), (2, 2)])
        """,
        """
        from api import evaluate
        def test_hidden():
            grid = [[1, 1], [1, 1]]
            # Two cost-2 paths: (0,0)->(0,1)->(1,1) vs (0,0)->(1,0)->(1,1); lex smaller wins!
            assert evaluate(grid, {}, (0, 0), (1, 1)) == (2, [(0, 0), (0, 1), (1, 1)])
            assert evaluate([[1, -1], [-1, 1]], {}, (0, 0), (1, 1)) is None
            assert evaluate([[0]], {}, (0, 0), (0, 0)) == (0, [(0, 0)])
        """,
    ),
    # 21. Canonical Huffman Codec
    _mk(
        "huffman_canonical_codec",
        "Implement a Canonical Huffman encoder/decoder handling empty input and single-symbol edge cases.",
        """
        # Canonical Huffman Codec
        Implement `encode(data: bytes) -> bytes` and `decode(blob: bytes) -> bytes` in `src/core.py`,
        and `evaluate(data: bytes)` in `src/api.py` returning `(len(encoded), decoded == data)`.
        Rules:
        - Must round-trip arbitrary byte strings (empty `b""`, single repeated byte `b"aaaa"`, all 256 byte values).
        - Build canonical code lengths (length-sorted, then symbol-sorted); single distinct symbol gets code length 1.
        - Self-contained header storing symbol count, `(symbol, bit_length)` table, original byte length, and bit-packed payload.
        - Raise ValueError on corrupted/truncated stream.
        """,
        """
        def encode(data: bytes) -> bytes:
            return b""
        def decode(blob: bytes) -> bytes:
            return b""
        """,
        """
        from core import decode, encode
        def evaluate(data: bytes):
            c = encode(data)
            return len(c), decode(c) == data
        """,
        """
        import heapq
        import struct
        from collections import Counter

        def _canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
            ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
            codes = {}
            code = 0
            prev_len = 0
            for sym, blen in ordered:
                code <<= (blen - prev_len)
                codes[sym] = (code, blen)
                code += 1
                prev_len = blen
            return codes

        def encode(data: bytes) -> bytes:
            n = len(data)
            if n == 0:
                return struct.pack(">IH", 0, 0)
            freq = Counter(data)
            if len(freq) == 1:
                sym = next(iter(freq))
                lengths = {sym: 1}
            else:
                uid = 0
                heap = []
                for sym, cnt in sorted(freq.items()):
                    heap.append((cnt, uid, sym))
                    uid += 1
                heapq.heapify(heap)
                while len(heap) > 1:
                    c1, _, n1 = heapq.heappop(heap)
                    c2, _, n2 = heapq.heappop(heap)
                    heapq.heappush(heap, (c1 + c2, uid, (n1, n2)))
                    uid += 1
                lengths = {}
                def _walk(node, depth):
                    if isinstance(node, int):
                        lengths[node] = depth
                    else:
                        _walk(node[0], depth + 1)
                        _walk(node[1], depth + 1)
                _walk(heap[0][2], 0)
            codes = _canonical_codes(lengths)
            out = bytearray(struct.pack(">IH", n, len(lengths)))
            for sym, blen in sorted(lengths.items()):
                out.append(sym)
                out.append(blen)
            acc = 0
            nbits = 0
            for b in data:
                code, blen = codes[b]
                acc = (acc << blen) | code
                nbits += blen
                while nbits >= 8:
                    nbits -= 8
                    out.append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
            if nbits > 0:
                out.append((acc << (8 - nbits)) & 0xFF)
            return bytes(out)

        def decode(blob: bytes) -> bytes:
            if len(blob) < 6:
                raise ValueError("truncated header")
            n, nsym = struct.unpack(">IH", blob[:6])
            if n == 0:
                if nsym != 0 or len(blob) != 6:
                    raise ValueError("invalid empty stream")
                return b""
            if nsym == 0 or len(blob) < 6 + 2 * nsym:
                raise ValueError("truncated table")
            lengths = {}
            pos = 6
            for _ in range(nsym):
                sym, blen = blob[pos], blob[pos + 1]
                pos += 2
                if blen == 0 or sym in lengths:
                    raise ValueError("invalid symbol table")
                lengths[sym] = blen
            codes = _canonical_codes(lengths)
            by_len: dict[int, dict[int, int]] = {}
            max_len = 0
            for sym, (code, blen) in codes.items():
                by_len.setdefault(blen, {})[code] = sym
                if blen > max_len:
                    max_len = blen
            out = bytearray()
            cur = 0
            cur_len = 0
            for byte in blob[pos:]:
                for shift in range(7, -1, -1):
                    if len(out) == n:
                        break
                    cur = (cur << 1) | ((byte >> shift) & 1)
                    cur_len += 1
                    tbl = by_len.get(cur_len)
                    if tbl is not None and cur in tbl:
                        out.append(tbl[cur])
                        cur = 0
                        cur_len = 0
                    elif cur_len > max_len:
                        raise ValueError("invalid huffman code")
            if len(out) != n:
                raise ValueError("truncated payload")
            return bytes(out)
        """,
        """
        from core import decode, encode

        def evaluate(data: bytes):
            c = encode(data)
            return len(c), decode(c) == data
        """,
        """
        from api import evaluate
        def test_public():
            raw = b"abracadabra!" * 20
            sz, ok = evaluate(raw)
            assert ok and sz < len(raw)
        """,
        """
        import pytest
        from api import evaluate
        from core import decode
        def test_hidden():
            for sample in (b"", b"Z" * 100, bytes(range(256)) * 3):
                _, ok = evaluate(sample)
                assert ok
            with pytest.raises(ValueError):
                decode(b"\\x00")
        """,
    ),
    # 22. Glob Wildcard Matcher (with ** and char classes, polynomial time)
    _mk(
        "glob_wildcard_matcher",
        "Implement a polynomial-time POSIX path glob matcher supporting *, ?, **, [abc], [a-z], [!a-z].",
        """
        # POSIX Path Glob Matcher
        Implement `glob_match(pattern, path)` in `src/core.py` and `evaluate(pattern, paths)` in `src/api.py`
        returning the list of matching paths.
        Rules:
        - `*` matches any sequence of non-`/` chars.
        - `?` matches any single non-`/` char.
        - `**` matches any sequence of chars INCLUDING `/` (including empty).
        - `[...]` matches one non-`/` char (`[a-z]`, `[!a-z]` negated). Unclosed `[` raises `ValueError`.
        - Must NOT suffer exponential backtracking on pathological patterns like `**a**a**a**b`.
        """,
        """
        def glob_match(pattern: str, path: str) -> bool:
            return False
        """,
        """
        from core import glob_match
        def evaluate(pattern, paths):
            return [p for p in paths if glob_match(pattern, p)]
        """,
        """
        from functools import lru_cache

        def _compile_pattern(pattern: str):
            toks = []
            i, n = 0, len(pattern)
            while i < n:
                if pattern[i] == "*":
                    if i + 1 < n and pattern[i + 1] == "*":
                        while i < n and pattern[i] == "*":
                            i += 1
                        if not toks or toks[-1] != ("STAR2", None):
                            toks.append(("STAR2", None))
                    else:
                        toks.append(("STAR", None))
                        i += 1
                elif pattern[i] == "?":
                    toks.append(("Q", None))
                    i += 1
                elif pattern[i] == "[":
                    j = i + 1
                    neg = False
                    if j < n and pattern[j] == "!":
                        neg = True
                        j += 1
                    chars = set()
                    closed = False
                    while j < n:
                        if pattern[j] == "]" and (j > i + 1 + int(neg)):
                            closed = True
                            j += 1
                            break
                        if j + 2 < n and pattern[j + 1] == "-" and pattern[j + 2] != "]":
                            lo, hi = ord(pattern[j]), ord(pattern[j + 2])
                            for c in range(lo, hi + 1):
                                chars.add(chr(c))
                            j += 3
                        else:
                            chars.add(pattern[j])
                            j += 1
                    if not closed:
                        raise ValueError("unclosed character class")
                    toks.append(("CLS", (neg, frozenset(chars))))
                    i = j
                else:
                    toks.append(("LIT", pattern[i]))
                    i += 1
            return tuple(toks)

        def glob_match(pattern: str, path: str) -> bool:
            toks = _compile_pattern(pattern)
            m, n = len(toks), len(path)

            @lru_cache(maxsize=None)
            def dp(pi: int, si: int) -> bool:
                if pi == m:
                    return si == n
                kind, val = toks[pi]
                if kind == "STAR2":
                    if dp(pi + 1, si):
                        return True
                    return si < n and dp(pi, si + 1)
                if kind == "STAR":
                    if dp(pi + 1, si):
                        return True
                    return si < n and path[si] != "/" and dp(pi, si + 1)
                if si == n:
                    return False
                ch = path[si]
                if kind == "Q":
                    return ch != "/" and dp(pi + 1, si + 1)
                if kind == "LIT":
                    return ch == val and dp(pi + 1, si + 1)
                neg, cset = val
                ok = (ch not in cset) if neg else (ch in cset)
                return ch != "/" and ok and dp(pi + 1, si + 1)

            return dp(0, 0)
        """,
        """
        from core import glob_match

        def evaluate(pattern, paths):
            return [p for p in paths if glob_match(pattern, p)]
        """,
        """
        from api import evaluate
        def test_public():
            paths = ["src/a.py", "src/sub/b.py", "src/c.txt", "a.py"]
            assert evaluate("src/**/*.py", paths) == ["src/sub/b.py"]
            assert evaluate("src/**.py", paths) == ["src/a.py", "src/sub/b.py"]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            paths = ["f1.py", "f2.py", "fa.py", "sub/f1.py"]
            assert evaluate("f[0-9].py", paths) == ["f1.py", "f2.py"]
            assert evaluate("f[!0-9].py", paths) == ["fa.py"]
            # Pathological non-match must finish instantaneously
            assert evaluate("**a**a**a**a**a**b", ["a" * 80]) == []
            with pytest.raises(ValueError):
                evaluate("[abc", ["a"])
        """,
    ),
    # 23. Crockford Base32 Codec
    _mk(
        "base32_crockford_codec",
        "Implement Crockford Base32 encoding and decoding with ambiguous-character normalization and optional mod-37 check symbol.",
        """
        # Crockford Base32 Codec
        Implement `encode_int(n, check=False)` and `decode_int(s, check=False)` in `src/core.py`,
        and `evaluate(mode, value, check=False)` in `src/api.py`.
        Rules:
        - Alphabet (32 chars): `0123456789ABCDEFGHJKMNPQRSTVWXYZ` (excludes I, L, O, U).
        - Extended check alphabet (37 chars): alphabet + `*~$=U`; check symbol is `EXT[n % 37]`.
        - Decoding ignores hyphens `-`, is case-insensitive, maps `I/L -> 1` and `O -> 0` (for payload digits).
        - Negative integer on encode, empty string, invalid char, or check symbol mismatch raises `ValueError`.
        """,
        """
        def encode_int(n: int, check: bool = False) -> str:
            return ""
        def decode_int(s: str, check: bool = False) -> int:
            return 0
        """,
        """
        from core import decode_int, encode_int
        def evaluate(mode, value, check=False):
            return encode_int(value, check=check) if mode == "encode" else decode_int(value, check=check)
        """,
        """
        ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
        EXT = ALPHABET + "*~$=U"
        DECODE_MAP = {ch: i for i, ch in enumerate(ALPHABET)}
        DECODE_MAP.update({"I": 1, "L": 1, "O": 0})
        CHECK_MAP = {ch: i for i, ch in enumerate(EXT)}

        def encode_int(n: int, check: bool = False) -> str:
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                raise ValueError("n must be non-negative int")
            if n == 0:
                body = "0"
            else:
                digits = []
                x = n
                while x > 0:
                    digits.append(ALPHABET[x & 31])
                    x >>= 5
                body = "".join(reversed(digits))
            if check:
                body += EXT[n % 37]
            return body

        def decode_int(s: str, check: bool = False) -> int:
            clean = s.replace("-", "").strip().upper()
            if not clean:
                raise ValueError("empty input")
            chk_sym = None
            if check:
                if len(clean) < 2:
                    raise ValueError("missing check symbol")
                chk_sym = clean[-1]
                clean = clean[:-1]
            val = 0
            for ch in clean:
                if ch not in DECODE_MAP:
                    raise ValueError(f"invalid char: {ch}")
                val = (val << 5) | DECODE_MAP[ch]
            if check:
                if chk_sym not in CHECK_MAP or CHECK_MAP[chk_sym] != (val % 37):
                    raise ValueError("checksum mismatch")
            return val
        """,
        """
        from core import decode_int, encode_int

        def evaluate(mode, value, check=False):
            if mode == "encode":
                return encode_int(value, check=check)
            if mode == "decode":
                return decode_int(value, check=check)
            raise ValueError(mode)
        """,
        """
        from api import evaluate
        def test_public():
            enc = evaluate("encode", 123456, check=True)
            assert evaluate("decode", enc.lower(), check=True) == 123456
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            assert evaluate("encode", 0) == "0"
            assert evaluate("encode", 32) == "10"
            assert evaluate("decode", "i-l-o") == (1 * 1024 + 1 * 32 + 0)
            c = evaluate("encode", 987654321, check=True)
            assert evaluate("decode", c, check=True) == 987654321
            with pytest.raises(ValueError):
                evaluate("decode", c[:-1] + ("0" if c[-1] != "0" else "1"), check=True)
            with pytest.raises(ValueError):
                evaluate("encode", -5)
        """,
    ),
    # 24. State-Machine Source Code Lexer
    _mk(
        "state_machine_lexer",
        "Implement a line/column-tracking source code lexer with comments, escaped strings, numbers, and identifiers.",
        """
        # Source Code Lexer
        Implement `lex(src)` in `src/core.py` and `evaluate(src)` in `src/api.py`.
        Returns list of `(kind, value, line, col)` tuples (1-based line and col):
        - Skip whitespace, `//...` line comments, and `/* ... */` block comments (unterminated block comment -> ValueError).
        - `STR`: double-quoted string supporting `\\n`, `\\t`, `\\"`, `\\\\` (unterminated or raw newline -> ValueError). Value is unescaped string.
        - `NUM`: integer or float with optional decimal and/or scientific exponent (`123`, `3.14`, `1e-5`, `2.5E+3`). Value is raw lexeme.
        - `IDENT`: `[A-Za-z_][A-Za-z0-9_]*`.
        - `SYM`: two-char operators `==`, `!=`, `<=`, `>=`, `&&`, `||`, or single punctuation `+-*/(){}[];,:=<>!`.
        Any other character raises `ValueError`.
        """,
        """
        def lex(src: str):
            return []
        """,
        """
        from core import lex
        def evaluate(src: str):
            return lex(src)
        """,
        """
        _TWO = {"==", "!=", "<=", ">=", "&&", "||"}
        _ONE = set("+-*/(){}[];,:=<>!")
        _ESC = {"n": "\\n", "t": "\\t", '"': '"', "\\\\": "\\\\"}

        def lex(src: str):
            out = []
            i, n = 0, len(src)
            line, col = 1, 1

            def adv(k=1):
                nonlocal i, line, col
                for _ in range(k):
                    if src[i] == "\\n":
                        line += 1
                        col = 1
                    else:
                        col += 1
                    i += 1

            while i < n:
                ch = src[i]
                if ch in " \\t\\r\\n":
                    adv()
                    continue
                if src[i:i + 2] == "//":
                    while i < n and src[i] != "\\n":
                        adv()
                    continue
                if src[i:i + 2] == "/*":
                    adv(2)
                    closed = False
                    while i < n:
                        if src[i:i + 2] == "*/":
                            adv(2)
                            closed = True
                            break
                        adv()
                    if not closed:
                        raise ValueError("unterminated block comment")
                    continue
                sl, sc = line, col
                if ch == '"':
                    adv()
                    buf = []
                    closed = False
                    while i < n:
                        c = src[i]
                        if c == "\\n":
                            raise ValueError("newline in string")
                        if c == '"':
                            adv()
                            closed = True
                            break
                        if c == "\\\\":
                            adv()
                            if i >= n or src[i] not in _ESC:
                                raise ValueError("invalid escape")
                            buf.append(_ESC[src[i]])
                            adv()
                        else:
                            buf.append(c)
                            adv()
                    if not closed:
                        raise ValueError("unterminated string")
                    out.append(("STR", "".join(buf), sl, sc))
                elif ch.isdigit():
                    start = i
                    while i < n and src[i].isdigit():
                        adv()
                    if i < n and src[i] == "." and i + 1 < n and src[i + 1].isdigit():
                        adv()
                        while i < n and src[i].isdigit():
                            adv()
                    if i < n and src[i] in "eE":
                        adv()
                        if i < n and src[i] in "+-":
                            adv()
                        if i >= n or not src[i].isdigit():
                            raise ValueError("bad exponent")
                        while i < n and src[i].isdigit():
                            adv()
                    out.append(("NUM", src[start:i], sl, sc))
                elif ch.isalpha() or ch == "_":
                    start = i
                    while i < n and (src[i].isalnum() or src[i] == "_"):
                        adv()
                    out.append(("IDENT", src[start:i], sl, sc))
                elif src[i:i + 2] in _TWO:
                    tok = src[i:i + 2]
                    adv(2)
                    out.append(("SYM", tok, sl, sc))
                elif ch in _ONE:
                    adv()
                    out.append(("SYM", ch, sl, sc))
                else:
                    raise ValueError(f"illegal char: {ch!r}")
            return out
        """,
        """
        from core import lex

        def evaluate(src: str):
            return lex(src)
        """,
        """
        from api import evaluate
        def test_public():
            code = 'x = 1.5e-2; // hi\\n/* multi\\nline */ s = "a\\\\nb" == y'
            toks = evaluate(code)
            assert [(k, v, l) for k, v, l, _ in toks] == [
                ("IDENT", "x", 1), ("SYM", "=", 1), ("NUM", "1.5e-2", 1), ("SYM", ";", 1),
                ("IDENT", "s", 3), ("SYM", "=", 3), ("STR", "a\\nb", 3), ("SYM", "==", 3), ("IDENT", "y", 3),
            ]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            assert evaluate('a != "q\\\\"w" && 42') == [
                ("IDENT", "a", 1, 1), ("SYM", "!=", 1, 3), ("STR", 'q"w', 1, 6),
                ("SYM", "&&", 1, 13), ("NUM", "42", 1, 16)
            ]
            with pytest.raises(ValueError):
                evaluate("/* unclosed")
            with pytest.raises(ValueError):
                evaluate('"bad\\\\q"')
            with pytest.raises(ValueError):
                evaluate("1e+")
        """,
    ),
    # 25. SHA-256 Merkle Tree & Inclusion Proof
    _mk(
        "merkle_audit_tree",
        "Implement a SHA-256 Merkle Tree with domain separation, inclusion proof generation, and independent verification.",
        """
        # SHA-256 Merkle Tree
        Implement `MerkleTree(leaves)` and `verify_proof(leaf, proof, root)` in `src/core.py`,
        and `evaluate(leaves, indices)` in `src/api.py` returning `(root_hex, [(idx, verify_ok), ...])`.
        Rules:
        - Empty `leaves` -> root is `sha256(b"").hexdigest()`.
        - Leaf hash: `sha256(b"\\x00" + leaf)`.
        - Internal node hash: `sha256(b"\\x01" + left + right)`.
        - If a level has an odd number of nodes, duplicate the last node.
        - `proof` is a list of `(side: "L"|"R", sibling_hex)` from leaf to root.
        """,
        """
        class MerkleTree:
            def __init__(self, leaves):
                self.root = ""
        def verify_proof(leaf, proof, root):
            return False
        """,
        """
        from core import MerkleTree, verify_proof
        def evaluate(leaves, indices):
            return "", []
        """,
        """
        import hashlib

        def _h_leaf(data: bytes) -> bytes:
            return hashlib.sha256(b"\\x00" + data).digest()

        def _h_node(left: bytes, right: bytes) -> bytes:
            return hashlib.sha256(b"\\x01" + left + right).digest()

        class MerkleTree:
            def __init__(self, leaves: list[bytes]):
                self.leaves = list(leaves)
                if not leaves:
                    self.levels = [[hashlib.sha256(b"").digest()]]
                else:
                    lvl = [_h_leaf(x) for x in leaves]
                    self.levels = [lvl]
                    while len(lvl) > 1:
                        if len(lvl) % 2 == 1:
                            lvl = lvl + [lvl[-1]]
                        nxt = [_h_node(lvl[i], lvl[i + 1]) for i in range(0, len(lvl), 2)]
                        self.levels.append(nxt)
                        lvl = nxt
                self.root = self.levels[-1][0].hex()

            def proof(self, idx: int) -> list[tuple[str, str]]:
                if not (0 <= idx < len(self.leaves)):
                    raise ValueError("leaf index out of range")
                res = []
                cur = idx
                for lvl in self.levels[:-1]:
                    padded = lvl + ([lvl[-1]] if len(lvl) % 2 == 1 else [])
                    if cur % 2 == 0:
                        res.append(("R", padded[cur + 1].hex()))
                    else:
                        res.append(("L", padded[cur - 1].hex()))
                    cur //= 2
                return res

        def verify_proof(leaf: bytes, proof: list[tuple[str, str]], root: str) -> bool:
            h = _h_leaf(leaf)
            for side, sib_hex in proof:
                sib = bytes.fromhex(sib_hex)
                if side == "L":
                    h = _h_node(sib, h)
                elif side == "R":
                    h = _h_node(h, sib)
                else:
                    return False
            return h.hex() == root
        """,
        """
        from core import MerkleTree, verify_proof

        def evaluate(leaves, indices):
            mt = MerkleTree(leaves)
            checks = []
            for idx in indices:
                p = mt.proof(idx)
                checks.append((idx, verify_proof(leaves[idx], p, mt.root)))
            return mt.root, checks
        """,
        """
        from api import evaluate
        def test_public():
            leaves = [b"a", b"b", b"c"]
            root, checks = evaluate(leaves, [0, 1, 2])
            assert len(root) == 64 and checks == [(0, True), (1, True), (2, True)]
        """,
        """
        from api import evaluate
        from core import MerkleTree, verify_proof
        def test_hidden():
            leaves = [f"item-{i}".encode() for i in range(5)]
            mt = MerkleTree(leaves)
            for i, lf in enumerate(leaves):
                p = mt.proof(i)
                assert verify_proof(lf, p, mt.root)
                assert not verify_proof(lf + b"!", p, mt.root)
            r_empty, c_empty = evaluate([], [])
            assert len(r_empty) == 64 and c_empty == []
            assert MerkleTree([b"a"]).root != MerkleTree([b"a", b"a"]).root
        """,
    ),
    # 26. Indexed Priority Task Queue (Reprioritize + Cancel + Ready-At)
    _mk(
        "priority_task_queue",
        "Implement a scheduled priority queue supporting O(log N) enqueue, reprioritize, cancel, and time-gated pop.",
        """
        # Indexed Priority Task Queue
        Implement `TaskQueue` in `src/core.py` and `evaluate(ops)` in `src/api.py`.
        Ops:
        - `("push", tid, priority, ready_at)`: add task (lower `priority` = higher urgency; tie-break by `ready_at`, then `tid`). Duplicate active `tid` raises `ValueError`.
        - `("reprioritize", tid, new_priority)`: update priority of active task; returns bool (False if not active).
        - `("cancel", tid)`: remove active task; returns bool.
        - `("pop", now)`: pop and return `tid` of highest-priority active task with `ready_at <= now`, or None if none ready.
        """,
        """
        class TaskQueue:
            def __init__(self):
                pass
        """,
        """
        from core import TaskQueue
        def evaluate(ops):
            return []
        """,
        """
        import heapq

        class TaskQueue:
            def __init__(self):
                self.active: dict[str, tuple[int, int, int]] = {}  # tid -> (prio, ready_at, gen)
                self.gen = 0
                self.ready_heap = []  # (prio, ready_at, tid, gen)
                self.delayed_heap = []  # (ready_at, prio, tid, gen)

            def push(self, tid: str, priority: int, ready_at: int) -> None:
                if tid in self.active:
                    raise ValueError(f"duplicate task: {tid}")
                self.gen += 1
                g = self.gen
                self.active[tid] = (priority, ready_at, g)
                heapq.heappush(self.delayed_heap, (ready_at, priority, tid, g))

            def reprioritize(self, tid: str, new_priority: int) -> bool:
                cur = self.active.get(tid)
                if cur is None:
                    return False
                _, ready_at, _ = cur
                self.gen += 1
                g = self.gen
                self.active[tid] = (new_priority, ready_at, g)
                heapq.heappush(self.delayed_heap, (ready_at, new_priority, tid, g))
                return True

            def cancel(self, tid: str) -> bool:
                return self.active.pop(tid, None) is not None

            def pop(self, now: int):
                while self.delayed_heap and self.delayed_heap[0][0] <= now:
                    ready_at, prio, tid, g = heapq.heappop(self.delayed_heap)
                    cur = self.active.get(tid)
                    if cur is not None and cur[2] == g:
                        heapq.heappush(self.ready_heap, (prio, ready_at, tid, g))
                while self.ready_heap:
                    prio, ready_at, tid, g = heapq.heappop(self.ready_heap)
                    cur = self.active.get(tid)
                    if cur is not None and cur[2] == g:
                        del self.active[tid]
                        return tid
                return None
        """,
        """
        from core import TaskQueue

        def evaluate(ops):
            q = TaskQueue()
            out = []
            for op in ops:
                k = op[0]
                if k == "push":
                    q.push(op[1], op[2], op[3])
                    out.append(None)
                elif k == "reprioritize":
                    out.append(q.reprioritize(op[1], op[2]))
                elif k == "cancel":
                    out.append(q.cancel(op[1]))
                elif k == "pop":
                    out.append(q.pop(op[1]))
                else:
                    raise ValueError(k)
            return out
        """,
        """
        from api import evaluate
        def test_public():
            ops = [
                ("push", "t1", 5, 10), ("push", "t2", 2, 20), ("push", "t3", 8, 5),
                ("pop", 10), ("reprioritize", "t3", 1), ("pop", 20), ("pop", 20)
            ]
            assert evaluate(ops) == [None, None, None, "t1", True, "t3", "t2"]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            ops = [
                ("push", "b", 1, 5), ("push", "a", 1, 5), ("push", "c", 1, 10),
                ("cancel", "a"), ("cancel", "a"), ("reprioritize", "a", 0),
                ("pop", 4), ("pop", 10), ("pop", 10), ("pop", 10)
            ]
            assert evaluate(ops) == [None, None, None, True, False, False, None, "b", "c", None]
            with pytest.raises(ValueError):
                evaluate([("push", "x", 1, 0), ("push", "x", 2, 0)])
        """,
    ),
    # 27. Recurring Calendar RRULE Expander
    _mk(
        "calendar_rrule_expand",
        "Expand recurring calendar rules (DAILY, WEEKLY with BYDAY, MONTHLY with day clamping) with INTERVAL, COUNT/UNTIL, and EXDATE.",
        """
        # Calendar RRULE Expander
        Implement `expand_rrule(dtstart, rule, exdates=())` in `src/core.py` and `evaluate(dtstart, rule, exdates=())` in `src/api.py`.
        - `dtstart`: `"YYYY-MM-DD"`.
        - `rule`: dict with `freq` (`"DAILY"|"WEEKLY"|"MONTHLY"`), optional `interval` (int >= 1, default 1),
          optional `byday` (list of `"MO","TU","WE","TH","FR","SA","SU"` for WEEKLY),
          and either `count` (int >= 0, total occurrences BEFORE exdate removal? No: RFC-5545 counts occurrences generated by rule BEFORE applying EXDATE) or `until` (`"YYYY-MM-DD"` inclusive).
        - `MONTHLY`: uses `dtstart.day`, skipping months that do not have that day (e.g. Jan 31 skips Feb, fires Mar 31).
        - Returns sorted list of `"YYYY-MM-DD"` strings excluding `exdates`.
        """,
        """
        def expand_rrule(dtstart, rule, exdates=()):
            return []
        """,
        """
        from core import expand_rrule
        def evaluate(dtstart, rule, exdates=()):
            return expand_rrule(dtstart, rule, exdates)
        """,
        """
        import calendar
        from datetime import date, timedelta

        _WD = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}

        def expand_rrule(dtstart: str, rule: dict, exdates=()) -> list[str]:
            start = date.fromisoformat(dtstart)
            freq = rule["freq"]
            interval = int(rule.get("interval", 1))
            if interval <= 0:
                raise ValueError("interval must be >= 1")
            count = rule.get("count")
            until = date.fromisoformat(rule["until"]) if rule.get("until") else None
            if count is None and until is None:
                raise ValueError("must specify count or until")
            ex = set(exdates)
            generated: list[date] = []

            def done():
                return count is not None and len(generated) >= count

            if freq == "DAILY":
                cur = start
                while not done() and (until is None or cur <= until):
                    generated.append(cur)
                    cur += timedelta(days=interval)
            elif freq == "WEEKLY":
                byday = rule.get("byday")
                days = sorted({_WD[d] for d in byday}) if byday else [start.weekday()]
                week_monday = start - timedelta(days=start.weekday())
                while not done():
                    for wd in days:
                        cand = week_monday + timedelta(days=wd)
                        if cand < start:
                            continue
                        if until is not None and cand > until:
                            week_monday = None
                            break
                        generated.append(cand)
                        if done():
                            break
                    if week_monday is None:
                        break
                    week_monday += timedelta(weeks=interval)
                    if until is not None and week_monday > until:
                        break
            elif freq == "MONTHLY":
                y, m, d = start.year, start.month, start.day
                while not done():
                    max_d = calendar.monthrange(y, m)[1]
                    if d <= max_d:
                        cand = date(y, m, d)
                        if until is not None and cand > until:
                            break
                        generated.append(cand)
                    elif until is not None and date(y, m, max_d) > until:
                        break
                    total_m = (y * 12 + (m - 1)) + interval
                    y, m = divmod(total_m, 12)
                    m += 1
            else:
                raise ValueError(f"unsupported freq: {freq}")
            return [d.isoformat() for d in generated if d.isoformat() not in ex]
        """,
        """
        from core import expand_rrule

        def evaluate(dtstart, rule, exdates=()):
            return expand_rrule(dtstart, rule, exdates)
        """,
        """
        from api import evaluate
        def test_public():
            res = evaluate("2026-01-05", {"freq": "WEEKLY", "interval": 2, "byday": ["MO", "WE"], "count": 4}, ["2026-01-07"])
            assert res == ["2026-01-05", "2026-01-19", "2026-01-21"]
        """,
        """
        from api import evaluate
        def test_hidden():
            assert evaluate("2026-01-31", {"freq": "MONTHLY", "count": 3}) == ["2026-01-31", "2026-03-31", "2026-05-31"]
            assert evaluate("2026-02-26", {"freq": "DAILY", "interval": 2, "until": "2026-03-04"}) == [
                "2026-02-26", "2026-02-28", "2026-03-02", "2026-03-04"
            ]
        """,
    ),
    # 28. Sparse CSR Matrix (Transpose & SpGEMM)
    _mk(
        "matrix_sparse_csr",
        "Implement Compressed Sparse Row (CSR) construction, transpose, and sparse matrix multiplication (SpGEMM).",
        """
        # Sparse CSR Matrix Operations
        Implement `CSRMatrix` (`from_triplets`, `transpose`, `matmul`, `to_triplets`) in `src/core.py`
        and `evaluate(shape_a, trips_a, shape_b, trips_b)` in `src/api.py` returning sorted non-zero triplets `(r, c, val)` of `(A @ B.T)` where `A` is `shape_a` and `B` is `shape_b` (so `A` cols must equal `B` cols; raise ValueError on mismatch).
        Duplicate triplets in input must be summed; exact zero entries must be pruned from CSR and output.
        """,
        """
        class CSRMatrix:
            pass
        """,
        """
        from core import CSRMatrix
        def evaluate(shape_a, trips_a, shape_b, trips_b):
            return []
        """,
        """
        class CSRMatrix:
            def __init__(self, nrows: int, ncols: int, indptr: list[int], indices: list[int], data: list[int]):
                self.nrows = nrows
                self.ncols = ncols
                self.indptr = indptr
                self.indices = indices
                self.data = data

            @classmethod
            def from_triplets(cls, nrows: int, ncols: int, triplets) -> "CSRMatrix":
                rows: list[dict[int, int]] = [{} for _ in range(nrows)]
                for r, c, v in triplets:
                    if not (0 <= r < nrows and 0 <= c < ncols):
                        raise ValueError("triplet out of bounds")
                    rows[r][c] = rows[r].get(c, 0) + v
                indptr = [0]
                indices = []
                data = []
                for rdict in rows:
                    for c in sorted(rdict):
                        v = rdict[c]
                        if v != 0:
                            indices.append(c)
                            data.append(v)
                    indptr.append(len(indices))
                return cls(nrows, ncols, indptr, indices, data)

            def transpose(self) -> "CSRMatrix":
                trips = []
                for r in range(self.nrows):
                    for k in range(self.indptr[r], self.indptr[r + 1]):
                        trips.append((self.indices[k], r, self.data[k]))
                return CSRMatrix.from_triplets(self.ncols, self.nrows, trips)

            def matmul(self, other: "CSRMatrix") -> "CSRMatrix":
                if self.ncols != other.nrows:
                    raise ValueError("incompatible shapes")
                indptr = [0]
                indices = []
                data = []
                for i in range(self.nrows):
                    acc: dict[int, int] = {}
                    for pa in range(self.indptr[i], self.indptr[i + 1]):
                        k = self.indices[pa]
                        va = self.data[pa]
                        for pb in range(other.indptr[k], other.indptr[k + 1]):
                            j = other.indices[pb]
                            acc[j] = acc.get(j, 0) + va * other.data[pb]
                    for j in sorted(acc):
                        if acc[j] != 0:
                            indices.append(j)
                            data.append(acc[j])
                    indptr.append(len(indices))
                return CSRMatrix(self.nrows, other.ncols, indptr, indices, data)

            def to_triplets(self) -> list[tuple[int, int, int]]:
                out = []
                for r in range(self.nrows):
                    for k in range(self.indptr[r], self.indptr[r + 1]):
                        out.append((r, self.indices[k], self.data[k]))
                return out
        """,
        """
        from core import CSRMatrix

        def evaluate(shape_a, trips_a, shape_b, trips_b):
            a = CSRMatrix.from_triplets(shape_a[0], shape_a[1], trips_a)
            b = CSRMatrix.from_triplets(shape_b[0], shape_b[1], trips_b)
            return a.matmul(b.transpose()).to_triplets()
        """,
        """
        from api import evaluate
        def test_public():
            a = [(0, 0, 2), (0, 1, 3), (1, 1, -1)]
            b = [(0, 0, 3), (0, 1, -2), (1, 1, 4)]
            # (0,0): 2*3 + 3*(-2) = 0 (pruned!), (0,1): 12, (1,0): 2, (1,1): -4
            assert evaluate((2, 2), a, (2, 2), b) == [(0, 1, 12), (1, 0, 2), (1, 1, -4)]
        """,
        """
        import pytest
        from api import evaluate
        def test_hidden():
            # Duplicate triplet accumulation + cancellation
            a = [(0, 0, 1), (0, 0, 2), (2, 2, 5)]
            b = [(0, 0, 4), (1, 2, 2)]
            assert evaluate((3, 3), a, (2, 3), b) == [(0, 0, 12), (2, 1, 10)]
            with pytest.raises(ValueError):
                evaluate((2, 3), [], (2, 2), [])
        """,
    ),
    # 29. Sliding-Window Circuit Breaker FSM
    _mk(
        "circuit_breaker_fsm",
        "Implement a Closed/Open/Half-Open Circuit Breaker FSM with sliding time-window failure rate.",
        """
        # Circuit Breaker FSM
        Implement `CircuitBreaker(window_s, fail_threshold, open_duration_s, half_open_successes)` in `src/core.py`
        and `evaluate(cfg, events)` in `src/api.py`.
        States: `"closed"`, `"open"`, `"half_open"`.
        - Starts `"closed"`.
        - Event `(ts, outcome)` where `outcome` is `"ok"` or `"fail"` (non-decreasing `ts`):
          1. If currently `"open"` and `ts >= opened_at + open_duration_s`, transition to `"half_open"` (`ho_ok = 0`).
          2. If `"open"`: reject call -> record `("rejected", "open")`.
          3. If `"closed"`: prune failures with `t <= ts - window_s`; if `outcome == "fail"`, append `ts`; if `len(failures) >= fail_threshold`, transition to `"open"` (`opened_at = ts`, clear failures). Record `("allowed", new_state)`.
          4. If `"half_open"`: if `outcome == "fail"`, immediately transition back to `"open"` (`opened_at = ts`, `ho_ok = 0`); else `ho_ok += 1`, and if `ho_ok >= half_open_successes`, transition to `"closed"` (clear failures). Record `("allowed", new_state)`.
        """,
        """
        class CircuitBreaker:
            def __init__(self, window_s, fail_threshold, open_duration_s, half_open_successes):
                self.state = "closed"
        """,
        """
        from core import CircuitBreaker
        def evaluate(cfg, events):
            return []
        """,
        """
        from collections import deque

        class CircuitBreaker:
            def __init__(self, window_s: int, fail_threshold: int, open_duration_s: int, half_open_successes: int):
                if window_s <= 0 or fail_threshold <= 0 or open_duration_s <= 0 or half_open_successes <= 0:
                    raise ValueError("invalid config")
                self.window_s = window_s
                self.fail_threshold = fail_threshold
                self.open_duration_s = open_duration_s
                self.half_open_successes = half_open_successes
                self.state = "closed"
                self.failures = deque()
                self.opened_at = 0
                self.ho_ok = 0
                self.last_ts = None

            def step(self, ts: int, outcome: str) -> tuple[str, str]:
                if self.last_ts is not None and ts < self.last_ts:
                    raise ValueError("non-monotonic timestamp")
                if outcome not in ("ok", "fail"):
                    raise ValueError("invalid outcome")
                self.last_ts = ts
                if self.state == "open" and ts >= self.opened_at + self.open_duration_s:
                    self.state = "half_open"
                    self.ho_ok = 0
                if self.state == "open":
                    return ("rejected", "open")
                if self.state == "closed":
                    cutoff = ts - self.window_s
                    while self.failures and self.failures[0] <= cutoff:
                        self.failures.popleft()
                    if outcome == "fail":
                        self.failures.append(ts)
                        if len(self.failures) >= self.fail_threshold:
                            self.state = "open"
                            self.opened_at = ts
                            self.failures.clear()
                    return ("allowed", self.state)
                # half_open
                if outcome == "fail":
                    self.state = "open"
                    self.opened_at = ts
                    self.ho_ok = 0
                else:
                    self.ho_ok += 1
                    if self.ho_ok >= self.half_open_successes:
                        self.state = "closed"
                        self.failures.clear()
                        self.ho_ok = 0
                return ("allowed", self.state)
        """,
        """
        from core import CircuitBreaker

        def evaluate(cfg, events):
            cb = CircuitBreaker(
                cfg["window_s"], cfg["fail_threshold"], cfg["open_duration_s"], cfg["half_open_successes"]
            )
            return [cb.step(ts, outcome) for ts, outcome in events]
        """,
        """
        from api import evaluate
        def test_public():
            cfg = {"window_s": 10, "fail_threshold": 2, "open_duration_s": 5, "half_open_successes": 2}
            ev = [(1, "fail"), (5, "fail"), (8, "ok"), (10, "ok"), (11, "ok")]
            assert evaluate(cfg, ev) == [
                ("allowed", "closed"), ("allowed", "open"), ("rejected", "open"),
                ("allowed", "half_open"), ("allowed", "closed"),
            ]
        """,
        """
        from api import evaluate
        def test_hidden():
            cfg = {"window_s": 5, "fail_threshold": 2, "open_duration_s": 10, "half_open_successes": 2}
            ev = [
                (0, "fail"), (5, "fail"),  # t=0 expired at t=5 (0 <= 5-5), so stays closed!
                (7, "fail"),               # 2 fails in (2, 7] -> open at 7
                (16, "ok"),                # still open (16 < 17)
                (17, "ok"),                # half_open, ho_ok=1
                (18, "fail"),              # half_open fail -> back to open at 18
                (27, "ok"),                # rejected
                (28, "ok"), (29, "ok"),    # half_open -> closed
            ]
            assert evaluate(cfg, ev) == [
                ("allowed", "closed"), ("allowed", "closed"), ("allowed", "open"),
                ("rejected", "open"), ("allowed", "half_open"), ("allowed", "open"),
                ("rejected", "open"), ("allowed", "half_open"), ("allowed", "closed"),
            ]
        """,
    ),
    # 30. Mini In-Memory SQL Query Executor
    _mk(
        "mini_sql_query_exec",
        "Implement an in-memory tabular query executor supporting WHERE, GROUP BY aggregates, HAVING, ORDER BY, and LIMIT.",
        """
        # Mini Tabular Query Executor
        Implement `run_query(rows, query)` in `src/core.py` and `evaluate(rows, query)` in `src/api.py`.
        `rows`: list of dicts.
        `query`: dict with optional keys:
        - `where`: list of `(col, op, val)` (AND-ed; ops: `=`, `!=`, `<`, `<=`, `>`, `>=`, `in`)
        - `group_by`: list of column names (if present, outputs one dict per group)
        - `select`: list of `col` or `(alias, agg, col)` where `agg` in `("count", "sum", "min", "max")` (`col="*"` allowed for `count`)
        - `having`: same predicate list format as `where`, evaluated on post-select/aggregate rows
        - `order_by`: list of `(col, "asc"|"desc")` (supports mixed asc/desc!)
        - `limit`: non-negative int
        """,
        """
        def run_query(rows, query):
            return []
        """,
        """
        from core import run_query
        def evaluate(rows, query):
            return run_query(rows, query)
        """,
        """
        from functools import cmp_to_key

        def _match_pred(row: dict, preds) -> bool:
            for col, op, val in preds:
                rv = row.get(col)
                if op == "=":
                    ok = rv == val
                elif op == "!=":
                    ok = rv != val
                elif op == "<":
                    ok = rv is not None and rv < val
                elif op == "<=":
                    ok = rv is not None and rv <= val
                elif op == ">":
                    ok = rv is not None and rv > val
                elif op == ">=":
                    ok = rv is not None and rv >= val
                elif op == "in":
                    ok = rv in val
                else:
                    raise ValueError(f"unknown op: {op}")
                if not ok:
                    return False
            return True

        def _agg(group: list[dict], func: str, col: str):
            if func == "count":
                return len(group) if col == "*" else sum(1 for r in group if r.get(col) is not None)
            vals = [r[col] for r in group if r.get(col) is not None]
            if not vals:
                return None
            if func == "sum":
                return sum(vals)
            if func == "min":
                return min(vals)
            if func == "max":
                return max(vals)
            raise ValueError(f"unknown agg: {func}")

        def run_query(rows: list[dict], query: dict) -> list[dict]:
            where = query.get("where") or []
            filtered = [r for r in rows if _match_pred(r, where)]
            group_by = query.get("group_by")
            select = query.get("select") or []
            if group_by is not None:
                groups: dict[tuple, list[dict]] = {}
                for r in filtered:
                    key = tuple(r.get(c) for c in group_by)
                    groups.setdefault(key, []).append(r)
                out = []
                for key, grp in groups.items():
                    rec = {}
                    for item in select:
                        if isinstance(item, str):
                            rec[item] = grp[0].get(item)
                        else:
                            alias, func, col = item
                            rec[alias] = _agg(grp, func, col)
                    out.append(rec)
            else:
                has_agg = any(not isinstance(it, str) for it in select)
                if has_agg:
                    rec = {}
                    for item in select:
                        alias, func, col = item
                        rec[alias] = _agg(filtered, func, col)
                    out = [rec]
                elif select:
                    out = [{c: r.get(c) for c in select} for r in filtered]
                else:
                    out = [dict(r) for r in filtered]

            having = query.get("having") or []
            if having:
                out = [r for r in out if _match_pred(r, having)]

            order_by = query.get("order_by") or []
            if order_by:
                def _cmp(a, b):
                    for col, direction in order_by:
                        va, vb = a.get(col), b.get(col)
                        if va == vb:
                            continue
                        if va is None:
                            res = -1
                        elif vb is None:
                            res = 1
                        else:
                            res = -1 if va < vb else 1
                        return -res if direction == "desc" else res
                    return 0
                out.sort(key=cmp_to_key(_cmp))

            limit = query.get("limit")
            if limit is not None:
                if limit < 0:
                    raise ValueError("negative limit")
                out = out[:limit]
            return out
        """,
        """
        from core import run_query

        def evaluate(rows, query):
            return run_query(rows, query)
        """,
        """
        from api import evaluate
        def test_public():
            rows = [
                {"dept": "eng", "sal": 100}, {"dept": "eng", "sal": 140},
                {"dept": "ops", "sal": 90}, {"dept": "ops", "sal": 110},
            ]
            q = {
                "where": [("sal", ">=", 95)],
                "group_by": ["dept"],
                "select": ["dept", ("total", "sum", "sal"), ("cnt", "count", "*")],
                "order_by": [("total", "desc"), ("dept", "asc")],
            }
            assert evaluate(rows, q) == [
                {"dept": "eng", "total": 240, "cnt": 2},
                {"dept": "ops", "total": 110, "cnt": 1},
            ]
        """,
        """
        from api import evaluate
        def test_hidden():
            rows = [
                {"g": "b", "v": 10}, {"g": "a", "v": 10}, {"g": "a", "v": 5},
                {"g": "c", "v": 1}, {"g": "b", "v": None},
            ]
            q = {
                "group_by": ["g"],
                "select": ["g", ("s", "sum", "v"), ("n", "count", "v")],
                "having": [("s", ">=", 10)],
                "order_by": [("s", "desc"), ("g", "asc")],
                "limit": 2,
            }
            assert evaluate(rows, q) == [{"g": "a", "s": 15, "n": 2}, {"g": "b", "s": 10, "n": 1}]
        """,
    ),
)

TRAIN_CODING_BY_ID: dict[str, RealisticTask] = {t.task_id: t for t in TRAIN_CODING_TASKS}


def eval_excluded_families() -> set[str]:
    """All evaluation suite families/task_ids that MUST NEVER appear in training."""
    fams: set[str] = set()
    for t in (*HARD_AGENT_TASKS, *UNSEEN_HARD_TASKS, *REALISTIC_TASKS):
        fams.add(t.family)
        fams.add(t.task_id)
    for dt in DIRECT_REGRESSION_TASKS:
        fams.add(dt.task_id)
    return fams


def verify_train_suite_integrity() -> dict[str, Any]:
    eval_ids = eval_excluded_families()
    assert len(TRAIN_CODING_TASKS) == 30, f"expected 30 train tasks, got {len(TRAIN_CODING_TASKS)}"
    assert len(TRAIN_CODING_BY_ID) == 30, "duplicate train task_id"
    checks = []
    for t in TRAIN_CODING_TASKS:
        assert t.split == "train"
        assert t.task_id not in eval_ids and t.family not in eval_ids, f"contamination: {t.task_id}"
        src = _source(t.files)
        ref = {**src, **t.reference_edits}
        checks.append((t.task_id, "starter_pub", src, {PUBLIC: t.files[PUBLIC]}, t.public_test_count, False))
        checks.append((t.task_id, "ref_pub", ref, {PUBLIC: t.files[PUBLIC]}, t.public_test_count, True))
        checks.append((t.task_id, "starter_hid", src, {HIDDEN: t.hidden_test}, t.hidden_test_count, False))
        checks.append((t.task_id, "ref_hid", ref, {HIDDEN: t.hidden_test}, t.hidden_test_count, True))
    results = _run_pytest_warm_batch([(src, tests) for _, _, src, tests, _, _ in checks])
    for (tid, tag, _, _, cnt, should_pass), (res, _) in zip(checks, results):
        ok = res.all_passed(cnt) if should_pass else (not res.all_passed(cnt))
        if not ok:
            raise AssertionError(f"{tid} [{tag}] expected pass={should_pass}, got rc={res.exit_code}\n{res.output}")
    return {"integrity_passed": True, "total_tasks": len(TRAIN_CODING_TASKS), "checks": len(checks)}
