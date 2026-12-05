"""Unseen Out-Of-Distribution Hard Generalization Benchmark (6 fresh multi-file algorithmic/systems tasks).

Completely disjoint from Bench-Realistic (24) and Bench-Hard (10) so gains cannot reflect overfitting.
Every task ships with:
  - Failing starter implementation (real public pytest failure),
  - Reference solution passing public + hidden property/stress tests in < 2.0s,
  - Strict separation between public smoke test and hidden edge-case/stress suite.
"""

from __future__ import annotations

from textwrap import dedent

from .bench_realistic import (
    HIDDEN, PUBLIC, RealisticTask, _run_pytest_warm_batch, _source,
)


def _t(text: str) -> str:
    return dedent(text).strip("\n") + "\n"


def _unseen_task(
    task_id: str,
    prompt: str,
    spec: str,
    core_bug: str,
    api_bug: str,
    core_fix: str,
    api_fix: str,
    public_test: str,
    hidden_test: str,
) -> RealisticTask:
    return RealisticTask(
        task_id=task_id,
        family=task_id,
        prompt=prompt,
        files={
            "docs/spec.md": _t(spec),
            "src/core.py": _t(core_bug),
            "src/api.py": _t(api_bug),
            PUBLIC: _t(public_test),
        },
        hidden_test=_t(hidden_test),
        reference_edits={"src/core.py": _t(core_fix), "src/api.py": _t(api_fix)},
        public_test_count=1,
        hidden_test_count=2,
        split="unseen_ood",
        final_evaluation_excluded=False,
    )


UNSEEN_HARD_TASKS: tuple[RealisticTask, ...] = (
    # 1. Exact Rational Polynomial Division, Monic GCD, and Extended Bezout
    _unseen_task(
        "exact_poly_gcd",
        "Fix rational polynomial arithmetic and extended GCD to satisfy docs/spec.md.",
        """
        # Exact Rational Polynomial GCD

        Polynomials are coefficient lists `[c0, c1, ..., cd]` in ascending powers of x (`c0 + c1*x + ...`).
        Canonical form strips trailing zeros; the zero polynomial is `[]`.
        Implement `evaluate(a, b)` returning `(g, s, t)` over exact `fractions.Fraction` where:
        - `g` is canonical and **monic** (leading coefficient == `Fraction(1)`) when `g != []`,
        - `s` and `t` are canonical `Fraction` lists satisfying `a*s + b*t == g`,
        - If both `a` and `b` are zero, return `([], [], [])`.
        - If one input is zero and the other is nonzero with leading coeff `L`, `g` is monic (`p / L`),
          the corresponding cofactor is `[Fraction(1) / L]`, and the other cofactor is `[]`.
        """,
        """
        from fractions import Fraction

        def trim(p):
            return [Fraction(c) for c in p]

        def poly_mul(a, b):
            return []

        def poly_divmod(a, b):
            return [], trim(a)
        """,
        """
        from core import trim

        def evaluate(a, b):
            return trim(a), [], []
        """,
        """
        from fractions import Fraction

        def trim(p):
            out = [Fraction(c) for c in p]
            while out and out[-1] == 0:
                out.pop()
            return out

        def poly_add(a, b):
            n = max(len(a), len(b))
            out = [Fraction(0)] * n
            for i, v in enumerate(a):
                out[i] += v
            for i, v in enumerate(b):
                out[i] += v
            return trim(out)

        def poly_sub(a, b):
            n = max(len(a), len(b))
            out = [Fraction(0)] * n
            for i, v in enumerate(a):
                out[i] += v
            for i, v in enumerate(b):
                out[i] -= v
            return trim(out)

        def poly_mul(a, b):
            a, b = trim(a), trim(b)
            if not a or not b:
                return []
            out = [Fraction(0)] * (len(a) + len(b) - 1)
            for i, x in enumerate(a):
                if x:
                    for j, y in enumerate(b):
                        out[i + j] += x * y
            return trim(out)

        def poly_divmod(a, b):
            a, b = trim(a), trim(b)
            if not b:
                raise ZeroDivisionError("division by zero polynomial")
            if len(a) < len(b):
                return [], a
            rem = list(a)
            db = len(b) - 1
            lb = b[-1]
            q = [Fraction(0)] * (len(a) - len(b) + 1)
            for i in range(len(q) - 1, -1, -1):
                coeff = rem[i + db] / lb
                q[i] = coeff
                if coeff:
                    for j in range(db + 1):
                        rem[i + j] -= coeff * b[j]
            return trim(q), trim(rem)

        def poly_extgcd(a, b):
            r0, r1 = trim(a), trim(b)
            s0, s1 = [Fraction(1)], []
            t0, t1 = [], [Fraction(1)]
            while r1:
                q, r2 = poly_divmod(r0, r1)
                r0, r1 = r1, r2
                s0, s1 = s1, poly_sub(s0, poly_mul(q, s1))
                t0, t1 = t1, poly_sub(t0, poly_mul(q, t1))
            if not r0:
                return [], [], []
            lead = r0[-1]
            inv = Fraction(1) / lead
            return [c * inv for c in r0], [c * inv for c in s0], [c * inv for c in t0]
        """,
        """
        from core import poly_extgcd

        def evaluate(a, b):
            return poly_extgcd(a, b)
        """,
        """
        from fractions import Fraction as F
        from api import evaluate

        def test_public():
            # (x - 1)(x + 1) and (x - 1)(x + 2) -> monic gcd (x - 1)
            g, s, t = evaluate([-1, 0, 1], [-2, 1, 1])
            assert g == [F(-1), F(1)]
        """,
        """
        from fractions import Fraction as F
        from random import Random
        from api import evaluate
        from core import poly_add, poly_mul, trim

        def test_property():
            assert evaluate([], []) == ([], [], [])
            assert evaluate([0, 0], [0]) == ([], [], [])
            assert evaluate([0, 2, 4], []) == ([F(0), F(1, 2), F(1)], [F(1, 4)], [])
            assert evaluate([], [6, -3]) == ([F(-2), F(1)], [], [F(-1, 3)])
            rng = Random(701)
            for _ in range(60):
                d = [rng.randint(-4, 4) for _ in range(rng.randint(1, 3))] + [rng.choice([-2, -1, 1, 2])]
                u = [rng.randint(-4, 4) for _ in range(rng.randint(1, 4))]
                v = [rng.randint(-4, 4) for _ in range(rng.randint(1, 4))]
                a, b = poly_mul(d, u), poly_mul(d, v)
                g, s, t = evaluate(a, b)
                if g:
                    assert g[-1] == F(1)
                    assert all(isinstance(x, F) for p in (g, s, t) for x in p)
                assert poly_add(poly_mul(a, s), poly_mul(b, t)) == g
                assert g == trim(g) and s == trim(s) and t == trim(t)

        def test_stress():
            # Degree-14 coprime cyclotomic-like pair
            a = [1] + [0] * 13 + [1]
            b = [1, 1] + [0] * 11 + [2]
            g, s, t = evaluate(a, b)
            assert g == [F(1)]
            assert poly_add(poly_mul(a, s), poly_mul(b, t)) == [F(1)]
        """,
    ),

    # 2. Yen's K-Shortest Simple Paths in Directed Weighted Graph
    _unseen_task(
        "dijkstra_k_shortest",
        "Fix the K-shortest simple paths solver according to docs/spec.md.",
        """
        # K-Shortest Simple Paths (Yen's Algorithm)

        Implement `evaluate(edges, start, goal, k)`:
        - `edges`: list of `(u, v, weight)` directed edges (`u, v` are strings, `weight` is int/float >= 0).
          Raise `ValueError` if any weight < 0 or `k < 1`.
        - Multiple parallel edges between the same `(u, v)` may exist; always use the minimum weight edge.
        - Self-loops cannot appear in a simple path (vertices must not repeat).
        - Return up to `k` shortest **simple** paths from `start` to `goal` as `[(total_cost, [v0, ..., vm]), ...]`.
        - Order by `(total_cost, path)` lexicographically.
        - If `start == goal`, the sole shortest simple path is `[(0, [start])]`.
        """,
        """
        def shortest_path(adj, start, goal, banned_nodes, banned_edges):
            return None
        """,
        """
        def evaluate(edges, start, goal, k):
            return []
        """,
        """
        import heapq

        def build_adj(edges):
            best = {}
            for u, v, w in edges:
                if w < 0:
                    raise ValueError("negative edge weight")
                if u == v:
                    continue
                if (u, v) not in best or w < best[(u, v)]:
                    best[(u, v)] = w
            adj = {}
            for (u, v), w in best.items():
                adj.setdefault(u, []).append((v, w))
            for u in adj:
                adj[u].sort()
            return adj

        def shortest_path(adj, start, goal, banned_nodes, banned_edges):
            if start in banned_nodes or goal in banned_nodes:
                return None
            pq = [(0, [start])]
            best = {}
            while pq:
                cost, path = heapq.heappop(pq)
                u = path[-1]
                key = (cost, path)
                if u in best:
                    continue
                best[u] = key
                if u == goal:
                    return cost, path
                for v, w in adj.get(u, ()):
                    if v in banned_nodes or (u, v) in banned_edges or v in best:
                        continue
                    heapq.heappush(pq, (cost + w, path + [v]))
            return None
        """,
        """
        import heapq
        from core import build_adj, shortest_path

        def evaluate(edges, start, goal, k):
            if k < 1:
                raise ValueError("k must be >= 1")
            adj = build_adj(edges)
            if start == goal:
                return [(0, [start])]
            first = shortest_path(adj, start, goal, set(), set())
            if first is None:
                return []
            found = [first]
            cand_heap = []
            cand_seen = {tuple(first[1])}
            edge_w = { (u, v): w for u, lst in adj.items() for v, w in lst }
            for _ in range(1, k):
                prev_cost, prev_path = found[-1]
                root_cost = 0
                for i in range(len(prev_path) - 1):
                    spur = prev_path[i]
                    root = prev_path[:i + 1]
                    banned_edges = set()
                    for _, p in found:
                        if len(p) > i + 1 and p[:i + 1] == root:
                            banned_edges.add((p[i], p[i + 1]))
                    banned_nodes = set(root[:-1])
                    res = shortest_path(adj, spur, goal, banned_nodes, banned_edges)
                    if res is not None:
                        spur_cost, spur_path = res
                        total_path = root[:-1] + spur_path
                        key = tuple(total_path)
                        if key not in cand_seen:
                            cand_seen.add(key)
                            heapq.heappush(cand_heap, (root_cost + spur_cost, total_path))
                    root_cost += edge_w[(prev_path[i], prev_path[i + 1])]
                if not cand_heap:
                    break
                found.append(heapq.heappop(cand_heap))
            return found
        """,
        """
        from api import evaluate

        def test_public():
            edges = [("A", "B", 1), ("B", "D", 1), ("A", "C", 2), ("C", "D", 1)]
            assert evaluate(edges, "A", "D", 2) == [(2, ["A", "B", "D"]), (3, ["A", "C", "D"])]
        """,
        """
        import pytest
        from api import evaluate

        def test_property():
            with pytest.raises(ValueError):
                evaluate([("A", "B", -1)], "A", "B", 1)
            with pytest.raises(ValueError):
                evaluate([], "A", "B", 0)
            assert evaluate([("A", "A", 0)], "A", "A", 3) == [(0, ["A"])]
            # Parallel edges + cycles + ties
            edges = [
                ("S", "A", 5), ("S", "A", 2), ("A", "T", 2),
                ("S", "B", 2), ("B", "T", 2), ("A", "B", 1), ("B", "A", 1),
                ("S", "S", 0), ("B", "C", 1), ("C", "B", 1), ("C", "T", 1),
            ]
            got = evaluate(edges, "S", "T", 6)
            expected = [
                (4, ["S", "A", "T"]),
                (4, ["S", "B", "C", "T"]),
                (4, ["S", "B", "T"]),
                (5, ["S", "A", "B", "C", "T"]),
                (5, ["S", "A", "B", "T"]),
                (5, ["S", "B", "A", "T"]),
            ]
            assert got == expected

        def test_stress():
            # 12-stage diamond ladder: 2^12 simple paths, request top 20
            edges = []
            for i in range(12):
                u, m1, m2, v = f"n{i}", f"a{i}", f"b{i}", f"n{i+1}"
                edges.extend([(u, m1, 1), (m1, v, 1), (u, m2, 1), (m2, v, 2)])
            got = evaluate(edges, "n0", "n12", 20)
            assert len(got) == 20
            assert got[0][0] == 24
            assert all(got[i][0] == 25 for i in range(1, 13))
            assert all(got[i][0] == 26 for i in range(13, 20))
            assert got == sorted(got)
            assert len({tuple(p) for _, p in got}) == 20
        """,
    ),

    # 3. Variable-Width MSB-First LZW Bit-Pack Codec with Clear Code
    _unseen_task(
        "lzw_bitpack_codec",
        "Implement variable-width LZW bit-packing compression and decompression per docs/spec.md.",
        """
        # Variable-Width LZW Bit-Pack Codec

        Implement `encode(data: bytes) -> bytes` and `decode(blob: bytes) -> bytes` and `evaluate(data: bytes)`:
        - `evaluate(data)` returns `(compressed_bytes, decompressed_bytes)`.
        - Initial dictionary: single bytes `0..255`, `CLEAR_CODE = 256`, `END_CODE = 257`, next code = `258`.
        - Initial code width = `9` bits, max code width = `12` bits (`MAX_DICT = 4096`).
        - Bits are packed **MSB-first** into bytes (remaining trailing bits in the final byte are 0-padded).
        - Start stream by emitting `CLEAR_CODE` at width 9 (for empty `b""`, emit `CLEAR_CODE` then `END_CODE`).
        - When assigning `next_code == (1 << width)` and `width < 12`, increment `width += 1` immediately for subsequent codes.
          (Decoder must mirror the exact 1-step delayed width transition so encoder/decoder stay bit-synchronized!)
        - When `next_code == 4096` (dictionary full), emit `CLEAR_CODE` at width 12, reset dictionary to `0..257` and `width = 9`.
        - End stream by emitting `END_CODE` at current width.
        """,
        """
        CLEAR_CODE = 256
        END_CODE = 257

        def encode(data: bytes) -> bytes:
            return data

        def decode(blob: bytes) -> bytes:
            return blob
        """,
        """
        from core import decode, encode

        def evaluate(data: bytes):
            c = encode(data)
            return c, decode(c)
        """,
        """
        CLEAR_CODE = 256
        END_CODE = 257
        MAX_DICT = 4096

        class _BitWriter:
            def __init__(self):
                self.buf = bytearray()
                self.acc = 0
                self.nbits = 0

            def write(self, value: int, width: int) -> None:
                self.acc = (self.acc << width) | value
                self.nbits += width
                while self.nbits >= 8:
                    self.nbits -= 8
                    self.buf.append((self.acc >> self.nbits) & 0xFF)
                    self.acc &= (1 << self.nbits) - 1

            def finish(self) -> bytes:
                if self.nbits > 0:
                    self.buf.append((self.acc << (8 - self.nbits)) & 0xFF)
                    self.acc = 0
                    self.nbits = 0
                return bytes(self.buf)

        class _BitReader:
            def __init__(self, data: bytes):
                self.data = data
                self.pos = 0
                self.acc = 0
                self.nbits = 0

            def read(self, width: int) -> int:
                while self.nbits < width:
                    if self.pos >= len(self.data):
                        raise ValueError("unexpected EOF in bit stream")
                    self.acc = (self.acc << 8) | self.data[self.pos]
                    self.pos += 1
                    self.nbits += 8
                self.nbits -= width
                val = (self.acc >> self.nbits) & ((1 << width) - 1)
                self.acc &= (1 << self.nbits) - 1
                return val

        def encode(data: bytes) -> bytes:
            w = _BitWriter()
            table = {bytes([i]): i for i in range(256)}
            next_code = 258
            width = 9
            w.write(CLEAR_CODE, width)
            if not data:
                w.write(END_CODE, width)
                return w.finish()
            cur = bytes([data[0]])
            for b in data[1:]:
                nxt = cur + bytes([b])
                if nxt in table:
                    cur = nxt
                else:
                    w.write(table[cur], width)
                    if next_code < MAX_DICT:
                        table[nxt] = next_code
                        next_code += 1
                        if next_code > (1 << width) and width < 12:
                            width += 1
                    else:
                        w.write(CLEAR_CODE, width)
                        table = {bytes([i]): i for i in range(256)}
                        next_code = 258
                        width = 9
                    cur = bytes([b])
            w.write(table[cur], width)
            w.write(END_CODE, width)
            return w.finish()

        def decode(blob: bytes) -> bytes:
            r = _BitReader(blob)
            table = {i: bytes([i]) for i in range(256)}
            next_code = 258
            width = 9
            out = bytearray()
            prev = None
            while True:
                code = r.read(width)
                if code == END_CODE:
                    break
                if code == CLEAR_CODE:
                    table = {i: bytes([i]) for i in range(256)}
                    next_code = 258
                    width = 9
                    prev = None
                    continue
                if code in table:
                    entry = table[code]
                elif code == next_code and prev is not None:
                    entry = prev + prev[:1]
                else:
                    raise ValueError(f"invalid LZW code {code}")
                out.extend(entry)
                if prev is not None and next_code < MAX_DICT:
                    table[next_code] = prev + entry[:1]
                    next_code += 1
                    if next_code >= (1 << width) and width < 12:
                        width += 1
                prev = entry
            return bytes(out)
        """,
        """
        from core import decode, encode

        def evaluate(data: bytes):
            c = encode(data)
            return c, decode(c)
        """,
        """
        from api import evaluate

        def test_public():
            raw = b"TOBEORNOTTOBEORTOBEORNOT"
            comp, dec = evaluate(raw)
            assert dec == raw and len(comp) < len(raw)
        """,
        """
        from random import Random
        from api import evaluate

        def test_property():
            for sample in (b"", b"A", b"A" * 1000, bytes(range(256)) * 4, b"ABABABABABABABAB"):
                comp, dec = evaluate(sample)
                assert dec == sample
            # Verify KwKwK edge case (repeated single symbol triggering code == next_code)
            comp, dec = evaluate(b"aaaaaaaaaaaaaaaabbbbbbbbbbbbbbbb")
            assert dec == b"aaaaaaaaaaaaaaaabbbbbbbbbbbbbbbb"
            assert len(comp) < 20

        def test_stress():
            # Trigger multiple dictionary fills (>4096 entries) and CLEAR_CODE resets
            rng = Random(42)
            payload = bytes(rng.randrange(16) for _ in range(18000)) + (b"pattern-1234567890" * 400)
            comp, dec = evaluate(payload)
            assert dec == payload
            assert len(comp) < len(payload)
        """,
    ),

    # 4. Raft Log Replication, Conflict Truncation, and Snapshot Compaction
    _unseen_task(
        "raft_log_compaction",
        "Fix the Raft follower log/snapshot state machine per docs/spec.md.",
        """
        # Raft Log Replication & Snapshot Compaction

        Log indices are 1-based (`0` means empty). A node tracks:
        - `current_term` (int, starts 0)
        - `snapshot_index`, `snapshot_term` (both start 0; entries `<= snapshot_index` are compacted)
        - `log`: list of `(index, term, cmd)` for entries strictly after `snapshot_index`
        - `commit_index` (int, starts 0, never decreases, always `>= snapshot_index`)

        Implement `evaluate(events)` processing a list of dicts and returning a list of `(ok, state_summary)` per event,
        where `state_summary = (current_term, snapshot_index, snapshot_term, last_index, last_term, commit_index)`:
        1. `{"op": "append", "term": T, "prev_index": PI, "prev_term": PT, "entries": [(idx, term, cmd), ...], "leader_commit": LC}`:
           - Reject (`False`) if `T < current_term`. If `T > current_term`, update `current_term = T`.
           - If `PI < snapshot_index`:
             - Slice away entries with `idx <= snapshot_index`.
             - If remaining entries exist, verify the first remaining entry has `idx == snapshot_index + 1` (else reject);
               if all entries are `<= snapshot_index`, succeed without modifying log and update commit_index safely.
           - Else check log has entry at `PI` with term `PT` (note: `PI == snapshot_index` matches `snapshot_term`). If not, reject (`False`).
           - For each incoming `(idx, eterm, cmd)`: if an existing entry at `idx` has a DIFFERENT term, truncate it and all following entries, then append; if same term, keep existing (do NOT truncate newer matching entries!).
           - Update `commit_index = max(commit_index, min(LC, last_index))`.
        2. `{"op": "snapshot", "term": T, "last_index": SI, "last_term": ST}`:
           - Reject (`False`) if `T < current_term`. If `T > current_term`, update `current_term = T`.
           - If `SI <= snapshot_index`: stale snapshot -> return `True` without modifying snapshot/log.
           - If existing log contains `(SI, ST, _)`, keep entries strictly after `SI`; else discard entire log.
           - Set `snapshot_index = SI`, `snapshot_term = ST`, `commit_index = max(commit_index, SI)`.
        """,
        """
        class RaftFollower:
            def __init__(self):
                self.current_term = 0
                self.snapshot_index = 0
                self.snapshot_term = 0
                self.log = []
                self.commit_index = 0

            def handle(self, ev):
                return False, (0, 0, 0, 0, 0, 0)
        """,
        """
        from core import RaftFollower

        def evaluate(events):
            f = RaftFollower()
            return [f.handle(ev) for ev in events]
        """,
        """
        class RaftFollower:
            def __init__(self):
                self.current_term = 0
                self.snapshot_index = 0
                self.snapshot_term = 0
                self.log = []  # entries at indices snapshot_index+1 .. last_index
                self.commit_index = 0

            def _last(self):
                if self.log:
                    return self.log[-1][0], self.log[-1][1]
                return self.snapshot_index, self.snapshot_term

            def _term_at(self, idx):
                if idx == self.snapshot_index:
                    return self.snapshot_term
                if idx < self.snapshot_index:
                    return None
                pos = idx - self.snapshot_index - 1
                if 0 <= pos < len(self.log):
                    return self.log[pos][1]
                return None

            def _summary(self):
                li, lt = self._last()
                return (self.current_term, self.snapshot_index, self.snapshot_term, li, lt, self.commit_index)

            def handle(self, ev):
                op = ev["op"]
                term = ev["term"]
                if term < self.current_term:
                    return False, self._summary()
                if term > self.current_term:
                    self.current_term = term
                if op == "append":
                    pi = ev["prev_index"]
                    pt = ev["prev_term"]
                    entries = list(ev["entries"])
                    lc = ev["leader_commit"]
                    if pi < self.snapshot_index:
                        entries = [e for e in entries if e[0] > self.snapshot_index]
                        if entries and entries[0][0] != self.snapshot_index + 1:
                            return False, self._summary()
                    else:
                        if self._term_at(pi) != pt:
                            return False, self._summary()
                    for idx, eterm, cmd in entries:
                        pos = idx - self.snapshot_index - 1
                        if pos < len(self.log):
                            if self.log[pos][1] != eterm:
                                del self.log[pos:]
                                self.log.append((idx, eterm, cmd))
                        elif pos == len(self.log):
                            self.log.append((idx, eterm, cmd))
                        else:
                            return False, self._summary()
                    li, _ = self._last()
                    if lc > self.commit_index:
                        self.commit_index = max(self.commit_index, min(lc, li))
                    return True, self._summary()
                if op == "snapshot":
                    si = ev["last_index"]
                    st = ev["last_term"]
                    if si <= self.snapshot_index:
                        return True, self._summary()
                    if self._term_at(si) == st:
                        cut = si - self.snapshot_index
                        self.log = self.log[cut:]
                    else:
                        self.log = []
                    self.snapshot_index = si
                    self.snapshot_term = st
                    if si > self.commit_index:
                        self.commit_index = si
                    return True, self._summary()
                raise ValueError(f"unknown op: {op}")
        """,
        """
        from core import RaftFollower

        def evaluate(events):
            f = RaftFollower()
            return [f.handle(ev) for ev in events]
        """,
        """
        from api import evaluate

        def test_public():
            res = evaluate([
                {"op": "append", "term": 1, "prev_index": 0, "prev_term": 0,
                 "entries": [(1, 1, "a"), (2, 1, "b")], "leader_commit": 1},
            ])
            assert res == [(True, (1, 0, 0, 2, 1, 1))]
        """,
        """
        from api import evaluate

        def test_property():
            events = [
                {"op": "append", "term": 2, "prev_index": 0, "prev_term": 0,
                 "entries": [(1, 1, "a"), (2, 2, "b"), (3, 2, "c")], "leader_commit": 2},
                # Out-of-order prefix append with matching terms must NOT truncate index 3!
                {"op": "append", "term": 2, "prev_index": 0, "prev_term": 0,
                 "entries": [(1, 1, "a")], "leader_commit": 1},
                # Stale term rejected
                {"op": "append", "term": 1, "prev_index": 3, "prev_term": 2,
                 "entries": [(4, 1, "x")], "leader_commit": 4},
                # Conflicting term at index 3 truncates index 3 and appends new term 3
                {"op": "append", "term": 3, "prev_index": 2, "prev_term": 2,
                 "entries": [(3, 3, "c2"), (4, 3, "d")], "leader_commit": 3},
                # Snapshot at index 3 with matching term 3 retains index 4
                {"op": "snapshot", "term": 3, "last_index": 3, "last_term": 3},
                # Append with prev_index < snapshot_index overlapping snapshot boundary
                {"op": "append", "term": 3, "prev_index": 2, "prev_term": 999,
                 "entries": [(3, 3, "c2"), (4, 3, "d"), (5, 3, "e")], "leader_commit": 5},
                # Stale snapshot ignored (returns True)
                {"op": "snapshot", "term": 3, "last_index": 2, "last_term": 2},
                # Snapshot with mismatching term drops suffix
                {"op": "snapshot", "term": 4, "last_index": 4, "last_term": 4},
            ]
            out = evaluate(events)
            assert out == [
                (True, (2, 0, 0, 3, 2, 2)),
                (True, (2, 0, 0, 3, 2, 2)),
                (False, (2, 0, 0, 3, 2, 2)),
                (True, (3, 0, 0, 4, 3, 3)),
                (True, (3, 3, 3, 4, 3, 3)),
                (True, (3, 3, 3, 5, 3, 5)),
                (True, (3, 3, 3, 5, 3, 5)),
                (True, (4, 4, 4, 4, 4, 5)),
            ]

        def test_stress():
            events = []
            for i in range(1, 501):
                events.append({"op": "append", "term": 1, "prev_index": i - 1, "prev_term": 1 if i > 1 else 0,
                               "entries": [(i, 1, f"k{i}")], "leader_commit": i})
                if i % 50 == 0:
                    events.append({"op": "snapshot", "term": 1, "last_index": i - 10, "last_term": 1})
            out = evaluate(events)
            assert all(ok for ok, _ in out)
            assert out[-1][1] == (1, 490, 1, 500, 1, 500)
        """,
    ),

    # 5. Earley Parser for General Context-Free Grammars (with Left Recursion & Nullables)
    _unseen_task(
        "earley_cfg_parser",
        "Fix the Earley CFG recognizer to handle left recursion and nullable productions per docs/spec.md.",
        """
        # Earley Context-Free Grammar Recognizer

        Implement `evaluate(grammar, start, strings)`:
        - `grammar`: `dict[str, list[list[str]]]` mapping each nonterminal name to a list of RHS symbol sequences.
          Any symbol NOT in `grammar` is a terminal token; an empty RHS `[]` is an epsilon (nullable) production.
        - `start`: start nonterminal name.
        - `strings`: list of token sequences (`list[str]`).
        - Return `list[bool]` indicating whether each token sequence is in `L(grammar, start)`.
        - Must correctly handle **left recursion**, **right recursion**, **cyclic/indirect nullables** (`A -> B`, `B -> eps`),
          and ambiguous grammars in polynomial time (Aycock-Horspool nullable advancement during prediction!).
        """,
        """
        def recognize(grammar, start, tokens):
            return False
        """,
        """
        from core import recognize

        def evaluate(grammar, start, strings):
            return [recognize(grammar, start, s) for s in strings]
        """,
        """
        def nullable_set(grammar):
            nullable = set()
            changed = True
            while changed:
                changed = False
                for lhs, prods in grammar.items():
                    if lhs in nullable:
                        continue
                    if any(all(sym in nullable for sym in rhs) for rhs in prods):
                        nullable.add(lhs)
                        changed = True
            return nullable

        def recognize(grammar, start, tokens):
            n = len(tokens)
            nullable = nullable_set(grammar)
            charts = [set() for _ in range(n + 1)]
            queues = [[] for _ in range(n + 1)]

            def add(pos, state):
                if state not in charts[pos]:
                    charts[pos].add(state)
                    queues[pos].append(state)

            for rhs in grammar.get(start, ()):
                add(0, (start, tuple(rhs), 0, 0))

            for i in range(n + 1):
                q = queues[i]
                idx = 0
                while idx < len(q):
                    lhs, rhs, dot, origin = q[idx]
                    idx += 1
                    if dot < len(rhs):
                        sym = rhs[dot]
                        if sym in grammar:
                            for prod in grammar[sym]:
                                add(i, (sym, tuple(prod), 0, i))
                            if sym in nullable:
                                add(i, (lhs, rhs, dot + 1, origin))
                        elif i < n and tokens[i] == sym:
                            add(i + 1, (lhs, rhs, dot + 1, origin))
                    else:
                        for plhs, prhs, pdot, porig in list(charts[origin]):
                            if pdot < len(prhs) and prhs[pdot] == lhs:
                                add(i, (plhs, prhs, pdot + 1, porig))

            return any(lhs == start and dot == len(rhs) and origin == 0
                       for lhs, rhs, dot, origin in charts[n])
        """,
        """
        from core import recognize

        def evaluate(grammar, start, strings):
            return [recognize(grammar, start, s) for s in strings]
        """,
        """
        from api import evaluate

        def test_public():
            g = {"E": [["E", "+", "T"], ["T"]], "T": [["n"]]}
            assert evaluate(g, "E", [["n", "+", "n"], ["+", "n"]]) == [True, False]
        """,
        """
        from api import evaluate

        def test_property():
            # Tricky Aycock-Horspool hidden left-recursive nullable grammar
            g = {
                "S": [["A", "S", "b"], ["x"]],
                "A": [["B"], ["a"]],
                "B": [[]],
            }
            assert evaluate(g, "S", [
                ["x"], ["a", "x", "b"], ["x", "b", "b"], ["a", "a", "x", "b", "b"],
                ["b"], ["a", "b"], [],
            ]) == [True, True, True, True, False, False, False]

            # Pure nullable + cyclic A -> B -> A | eps
            g2 = {"S": [["A", "A"]], "A": [["B"], ["1"]], "B": [["A"], []]}
            assert evaluate(g2, "S", [[], ["1"], ["1", "1"], ["1", "1", "1"]]) == [True, True, True, False]

        def test_stress():
            # Highly ambiguous grammar S -> S S | a (Catalan explosion for backtracking; O(n^3) for Earley)
            g = {"S": [["S", "S"], ["a"]]}
            assert evaluate(g, "S", [["a"] * 35, ["a"] * 34 + ["b"]]) == [True, False]
        """,
    ),

    # 6. B-Tree with Insert/Split, Delete/Borrow/Merge, and Range Query
    _unseen_task(
        "b_tree_split_merge",
        "Fix the B-Tree insert, delete (borrow/merge), and range query implementation per docs/spec.md.",
        """
        # In-Memory B-Tree (Minimum Degree t >= 2)

        Implement `BTree(t)` (`t >= 2`, else `ValueError`) supporting:
        - `insert(key, value)`: insert or overwrite `key` with `value` (no duplicate keys!).
        - `delete(key) -> bool`: remove `key` if present (rebalancing via borrow or merge), returning `True` if deleted else `False`.
        - `get(key)`: return value or `None`.
        - `range_query(lo, hi)`: return sorted list of `(key, value)` with `lo <= key <= hi`.
        - `check_invariants()`: verify B-tree height uniformity, sorted keys, node key-count bounds (`t-1 <= len(keys) <= 2t-1` for non-root, `<= 2t-1` for root), and child-count == `len(keys) + 1` for internal nodes.
        Implement `evaluate(t, ops)` applying ops `("put", k, v)`, `("del", k)`, `("get", k)`, `("range", lo, hi)` and returning outputs of `"del"`, `"get"`, `"range"` plus final `check_invariants()` check.
        """,
        """
        class BTree:
            def __init__(self, t):
                self.t = t
                self.data = {}

            def insert(self, key, value):
                self.data[key] = value

            def delete(self, key):
                return False

            def get(self, key):
                return None

            def range_query(self, lo, hi):
                return []

            def check_invariants(self):
                return False
        """,
        """
        from core import BTree

        def evaluate(t, ops):
            tree = BTree(t)
            out = []
            for op in ops:
                if op[0] == "put":
                    tree.insert(op[1], op[2])
                elif op[0] == "del":
                    out.append(tree.delete(op[1]))
                elif op[0] == "get":
                    out.append(tree.get(op[1]))
                elif op[0] == "range":
                    out.append(tree.range_query(op[1], op[2]))
            assert tree.check_invariants()
            return out
        """,
        """
        from bisect import bisect_left

        class _Node:
            __slots__ = ("leaf", "keys", "vals", "children")

            def __init__(self, leaf: bool):
                self.leaf = leaf
                self.keys = []
                self.vals = []
                self.children = []

        class BTree:
            def __init__(self, t: int):
                if t < 2:
                    raise ValueError("minimum degree t must be >= 2")
                self.t = t
                self.root = _Node(True)

            def get(self, key):
                node = self.root
                while True:
                    i = bisect_left(node.keys, key)
                    if i < len(node.keys) and node.keys[i] == key:
                        return node.vals[i]
                    if node.leaf:
                        return None
                    node = node.children[i]

            def _split_child(self, parent: _Node, idx: int) -> None:
                t = self.t
                full = parent.children[idx]
                right = _Node(full.leaf)
                mid_k, mid_v = full.keys[t - 1], full.vals[t - 1]
                right.keys = full.keys[t:]
                right.vals = full.vals[t:]
                full.keys = full.keys[:t - 1]
                full.vals = full.vals[:t - 1]
                if not full.leaf:
                    right.children = full.children[t:]
                    full.children = full.children[:t]
                parent.keys.insert(idx, mid_k)
                parent.vals.insert(idx, mid_v)
                parent.children.insert(idx + 1, right)

            def insert(self, key, value) -> None:
                # Overwrite fast path if key already exists (avoids unnecessary splits)
                node = self.root
                while True:
                    i = bisect_left(node.keys, key)
                    if i < len(node.keys) and node.keys[i] == key:
                        node.vals[i] = value
                        return
                    if node.leaf:
                        break
                    node = node.children[i]
                if len(self.root.keys) == 2 * self.t - 1:
                    new_root = _Node(False)
                    new_root.children.append(self.root)
                    self._split_child(new_root, 0)
                    self.root = new_root
                self._insert_nonfull(self.root, key, value)

            def _insert_nonfull(self, node: _Node, key, value) -> None:
                i = bisect_left(node.keys, key)
                if node.leaf:
                    node.keys.insert(i, key)
                    node.vals.insert(i, value)
                    return
                if len(node.children[i].keys) == 2 * self.t - 1:
                    self._split_child(node, i)
                    if key > node.keys[i]:
                        i += 1
                self._insert_nonfull(node.children[i], key, value)

            def _merge(self, node: _Node, idx: int) -> None:
                left = node.children[idx]
                right = node.children[idx + 1]
                left.keys.append(node.keys.pop(idx))
                left.vals.append(node.vals.pop(idx))
                left.keys.extend(right.keys)
                left.vals.extend(right.vals)
                if not left.leaf:
                    left.children.extend(right.children)
                node.children.pop(idx + 1)

            def _ensure_min(self, node: _Node, idx: int) -> int:
                t = self.t
                child = node.children[idx]
                if len(child.keys) >= t:
                    return idx
                if idx > 0 and len(node.children[idx - 1].keys) >= t:
                    sib = node.children[idx - 1]
                    child.keys.insert(0, node.keys[idx - 1])
                    child.vals.insert(0, node.vals[idx - 1])
                    node.keys[idx - 1] = sib.keys.pop()
                    node.vals[idx - 1] = sib.vals.pop()
                    if not child.leaf:
                        child.children.insert(0, sib.children.pop())
                    return idx
                if idx + 1 < len(node.children) and len(node.children[idx + 1].keys) >= t:
                    sib = node.children[idx + 1]
                    child.keys.append(node.keys[idx])
                    child.vals.append(node.vals[idx])
                    node.keys[idx] = sib.keys.pop(0)
                    node.vals[idx] = sib.vals.pop(0)
                    if not child.leaf:
                        child.children.append(sib.children.pop(0))
                    return idx
                if idx + 1 < len(node.children):
                    self._merge(node, idx)
                    return idx
                self._merge(node, idx - 1)
                return idx - 1

            def _delete(self, node: _Node, key) -> bool:
                i = bisect_left(node.keys, key)
                if i < len(node.keys) and node.keys[i] == key:
                    if node.leaf:
                        node.keys.pop(i)
                        node.vals.pop(i)
                        return True
                    t = self.t
                    if len(node.children[i].keys) >= t:
                        cur = node.children[i]
                        while not cur.leaf:
                            cur = cur.children[-1]
                        pk, pv = cur.keys[-1], cur.vals[-1]
                        node.keys[i], node.vals[i] = pk, pv
                        return self._delete(node.children[i], pk)
                    if len(node.children[i + 1].keys) >= t:
                        cur = node.children[i + 1]
                        while not cur.leaf:
                            cur = cur.children[0]
                        sk, sv = cur.keys[0], cur.vals[0]
                        node.keys[i], node.vals[i] = sk, sv
                        return self._delete(node.children[i + 1], sk)
                    self._merge(node, i)
                    return self._delete(node.children[i], key)
                if node.leaf:
                    return False
                idx = self._ensure_min(node, i)
                return self._delete(node.children[idx], key)

            def delete(self, key) -> bool:
                ok = self._delete(self.root, key)
                if not self.root.leaf and len(self.root.keys) == 0:
                    self.root = self.root.children[0]
                return ok

            def range_query(self, lo, hi):
                out = []
                if lo > hi:
                    return out

                def walk(node: _Node):
                    i = bisect_left(node.keys, lo)
                    while i < len(node.keys):
                        if not node.leaf:
                            walk(node.children[i])
                        if node.keys[i] > hi:
                            return
                        if node.keys[i] >= lo:
                            out.append((node.keys[i], node.vals[i]))
                        i += 1
                    if not node.leaf:
                        walk(node.children[len(node.keys)])

                walk(self.root)
                return out

            def check_invariants(self) -> bool:
                t = self.t
                depths = set()

                def walk(node: _Node, depth: int, lo, hi, is_root: bool) -> bool:
                    klen = len(node.keys)
                    if klen != len(node.vals) or klen > 2 * t - 1:
                        return False
                    if not is_root and klen < t - 1:
                        return False
                    for idx in range(klen):
                        k = node.keys[idx]
                        if lo is not None and not (lo < k):
                            return False
                        if hi is not None and not (k < hi):
                            return False
                        if idx > 0 and not (node.keys[idx - 1] < k):
                            return False
                    if node.leaf:
                        if node.children:
                            return False
                        depths.add(depth)
                        return True
                    if len(node.children) != klen + 1:
                        return False
                    for idx, ch in enumerate(node.children):
                        c_lo = lo if idx == 0 else node.keys[idx - 1]
                        c_hi = hi if idx == klen else node.keys[idx]
                        if not walk(ch, depth + 1, c_lo, c_hi, False):
                            return False
                    return True

                return walk(self.root, 0, None, None, True) and len(depths) == 1
        """,
        """
        from core import BTree

        def evaluate(t, ops):
            tree = BTree(t)
            out = []
            for op in ops:
                if op[0] == "put":
                    tree.insert(op[1], op[2])
                elif op[0] == "del":
                    out.append(tree.delete(op[1]))
                elif op[0] == "get":
                    out.append(tree.get(op[1]))
                elif op[0] == "range":
                    out.append(tree.range_query(op[1], op[2]))
            assert tree.check_invariants()
            return out
        """,
        """
        from api import evaluate

        def test_public():
            out = evaluate(2, [("put", 3, "c"), ("put", 1, "a"), ("put", 2, "b"), ("range", 1, 3), ("del", 2), ("get", 2)])
            assert out == [[(1, "a"), (2, "b"), (3, "c")], True, None]
        """,
        """
        from random import Random
        from api import evaluate

        def test_property():
            for t in (2, 3):
                rng = Random(100 + t)
                ref = {}
                ops = []
                expected = []
                for step in range(400):
                    r = rng.random()
                    k = rng.randint(0, 60)
                    if r < 0.55:
                        ops.append(("put", k, step))
                        ref[k] = step
                    elif r < 0.80:
                        ops.append(("del", k))
                        expected.append(ref.pop(k, None) is not None)
                    elif r < 0.92:
                        ops.append(("get", k))
                        expected.append(ref.get(k))
                    else:
                        a, b = sorted((rng.randint(0, 60), rng.randint(0, 60)))
                        ops.append(("range", a, b))
                        expected.append(sorted((kk, vv) for kk, vv in ref.items() if a <= kk <= b))
                assert evaluate(t, ops) == expected

        def test_stress():
            ops = [("put", i, i * 2) for i in range(1500)]
            ops += [("del", i) for i in range(0, 1500, 2)]
            ops += [("range", 100, 200)]
            out = evaluate(4, ops)
            assert out[-1] == [(i, i * 2) for i in range(101, 200, 2)]
        """,
    ),
)


def verify_unseen_hard_integrity() -> dict[str, object]:
    """Verify all 6 unseen OOD tasks fail on starter and pass public+hidden on reference in <2.0s."""
    if len(UNSEEN_HARD_TASKS) != 6 or len({t.task_id for t in UNSEEN_HARD_TASKS}) != 6:
        raise AssertionError("unseen_hard manifest cardinality changed")
    jobs = []
    specs = []
    for task in UNSEEN_HARD_TASKS:
        src = _source(task.files)
        pub = {PUBLIC: task.files[PUBLIC]}
        jobs.append((src, pub))
        specs.append(("red", task.task_id, task.public_test_count, None))
        jobs.append(({**src, **task.reference_edits}, {**pub, HIDDEN: task.hidden_test}))
        specs.append(("green", task.task_id, task.public_test_count + task.hidden_test_count, 2.0))
    for (kind, tid, count, limit_s), (res, elapsed) in zip(specs, _run_pytest_warm_batch(jobs)):
        if limit_s is not None and elapsed > limit_s:
            raise AssertionError(f"{tid} ({kind}) exceeded {limit_s}s: {elapsed:.2f}s")
        if kind == "red" and not res.assertion_failure(count):
            raise AssertionError(f"{tid} starter did not fail cleanly: {res.output}")
        if kind == "green" and not res.all_passed(count):
            raise AssertionError(f"{tid} reference failed: {res.output}")
    return {"integrity_passed": True, "unseen_tasks": len(UNSEEN_HARD_TASKS), "pytest_runs": len(jobs)}
