"""HeldOut50 benchmark, Part A (25 hard multi-file algorithmic/systems repair tasks).

Constructed blind to every solver under evaluation and disjoint from all earlier suites.
Every task ships with:
  - docs/spec.md: a self-contained specification of ``evaluate(...)``,
  - src/core.py + src/api.py: a realistic starter whose core logic is subtly wrong or incomplete,
  - tests/test_public.py: smoke tests that fail on the starter (they import only ``api``),
  - a hidden suite (edge cases, invariants, brute-force cross-checks with fixed seeds, stress),
  - reference edits that pass the public and the hidden suite.

Standard library only; valid on Python 3.11-3.13 on Windows and Linux.
"""

from __future__ import annotations

import re
from textwrap import dedent

from .bench_realistic import HIDDEN, PUBLIC, RealisticTask

__all__ = ["HELDOUT50_A"]

_TEST_DEF = re.compile(r"^def test_\w+\(", re.MULTILINE)
_TASKS: list[RealisticTask] = []


def _t(text: str) -> str:
    return dedent(text).strip("\n") + "\n"


def _ho(
    task_id: str,
    prompt: str,
    spec: str,
    core: str,
    api: str,
    public: str,
    hidden: str,
    bugs: tuple[tuple[str, str], ...] = (),
    starter_core: str | None = None,
    starter_api: str | None = None,
) -> None:
    """Register one task.

    ``core``/``api`` are the reference sources.  The starter core is either given verbatim
    (``starter_core``) or derived from the reference by applying each ``(old, new)`` pair in
    ``bugs`` exactly once; a pair that does not match exactly once is a construction error.
    """
    core_ref = _t(core)
    api_ref = _t(api)
    if starter_core is None:
        if not bugs:
            raise ValueError(f"{task_id}: starter would equal the reference")
        broken = core_ref
        for old, new in bugs:
            if broken.count(old) != 1:
                raise ValueError(f"{task_id}: starter patch does not match exactly once: {old!r}")
            broken = broken.replace(old, new)
    else:
        broken = _t(starter_core)
    public_src = _t(public)
    hidden_src = _t(hidden)
    _TASKS.append(RealisticTask(
        task_id=task_id,
        family=task_id,
        prompt=prompt,
        files={
            "docs/spec.md": _t(spec),
            "src/core.py": broken,
            "src/api.py": api_ref if starter_api is None else _t(starter_api),
            PUBLIC: public_src,
        },
        hidden_test=hidden_src,
        reference_edits={"src/core.py": core_ref, "src/api.py": api_ref},
        public_test_count=len(_TEST_DEF.findall(public_src)),
        hidden_test_count=len(_TEST_DEF.findall(hidden_src)),
        split="heldout50",
        final_evaluation_excluded=False,
        max_turns=16,
        max_turn_tokens=2048,
        total_gen_token_budget=16_384,
        total_prefill_token_budget=196_608,
        total_tool_call_budget=24,
        wall_clock_budget_s=900,
    ))


# ---------------------------------------------------------------------------------------
# 1. Maximum flow and the minimal source side of a minimum cut
# ---------------------------------------------------------------------------------------
_ho(
    "ho_01_dinic_min_cut",
    "Flow values and cut sides reported by the network analyser are wrong on directed "
    "networks. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Maximum flow and minimal minimum cut

`evaluate(n, edges, s, t)` (in `src/api.py`) analyses a directed flow network.

## Input
- `n`: number of nodes; nodes are the integers `0 .. n-1`.
- `edges`: a list of `(u, v, capacity)` triples describing directed arcs `u -> v`.
  Capacities are integers `>= 0`. Parallel arcs are allowed and their capacities add up.
  Arcs in both directions between the same pair are independent arcs. Self-loops
  (`u == v`) are allowed and never carry useful flow.
- `s`, `t`: source and sink.

The input must not be mutated.

## Output
A tuple `(max_flow, source_side)`:
- `max_flow` (int): the value of a maximum `s`-`t` flow.
- `source_side` (list of int, ascending): the set of nodes that are reachable from `s` in
  the residual graph of a maximum flow (a residual arc is usable when its residual
  capacity is strictly positive). This set does not depend on which maximum flow is
  used: it is the unique smallest set `S` with `s in S`, `t not in S` whose outgoing arcs
  have total capacity `max_flow`. It is the intersection of the source sides of all
  minimum cuts, so a node belongs to it only if every minimum cut keeps it on the
  source side.

Examples: `evaluate(3, [(0, 1, 1), (1, 2, 1)], 0, 2) == (1, [0])` (node 1 is not reachable
in the residual graph because arc `0 -> 1` is saturated), and
`evaluate(3, [(0, 1, 2)], 0, 2) == (0, [0, 1])`.

## Errors
Raise `ValueError` when `s` or `t` is not in `0 .. n-1`, when `s == t`, when an arc
endpoint is not in `0 .. n-1`, or when a capacity is negative.

## Limits
`n <= 500`, up to 5000 arcs, capacities up to `10**9`. Results must be exact integers.
""",
    core=r"""
from collections import deque


def _build(n, edges):
    graph = [[] for _ in range(n)]
    for u, v, cap in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("arc endpoint out of range")
        if cap < 0:
            raise ValueError("negative capacity")
        if u == v:
            continue
        # arc layout: [target, residual capacity, index of the paired arc]
        graph[u].append([v, cap, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])
    return graph


def _levels(graph, s):
    level = [-1] * len(graph)
    level[s] = 0
    queue = deque([s])
    while queue:
        x = queue.popleft()
        for to, cap, _ in graph[x]:
            if cap > 0 and level[to] < 0:
                level[to] = level[x] + 1
                queue.append(to)
    return level


def _augment(graph, level, cursor, x, t, limit):
    if x == t:
        return limit
    while cursor[x] < len(graph[x]):
        arc = graph[x][cursor[x]]
        to, cap, rev = arc
        if cap > 0 and level[to] == level[x] + 1:
            pushed = _augment(graph, level, cursor, to, t, min(limit, cap))
            if pushed:
                arc[1] -= pushed
                graph[to][rev][1] += pushed
                return pushed
        cursor[x] += 1
    return 0


def _source_side(graph, s, t):
    # nodes reachable from the source through arcs with spare residual capacity
    seen = [False] * len(graph)
    seen[s] = True
    stack = [s]
    while stack:
        x = stack.pop()
        for to, cap, _ in graph[x]:
            if cap > 0 and not seen[to]:
                seen[to] = True
                stack.append(to)
    return [v for v in range(len(graph)) if seen[v]]


def max_flow_min_cut(n, edges, s, t):
    if not (0 <= s < n and 0 <= t < n):
        raise ValueError("terminal out of range")
    if s == t:
        raise ValueError("source and sink must differ")
    graph = _build(n, edges)
    limit = sum(cap for _, _, cap in edges) + 1
    flow = 0
    while True:
        level = _levels(graph, s)
        if level[t] < 0:
            break
        cursor = [0] * n
        while True:
            pushed = _augment(graph, level, cursor, s, t, limit)
            if not pushed:
                break
            flow += pushed
    return flow, _source_side(graph, s, t)
""",
    bugs=(
        ("        graph[v].append([u, 0, len(graph[u]) - 1])\n",
         "        graph[v].append([u, cap, len(graph[u]) - 1])\n"),
        ("    # nodes reachable from the source through arcs with spare residual capacity\n"
         "    seen = [False] * len(graph)\n"
         "    seen[s] = True\n"
         "    stack = [s]\n"
         "    while stack:\n"
         "        x = stack.pop()\n"
         "        for to, cap, _ in graph[x]:\n"
         "            if cap > 0 and not seen[to]:\n"
         "                seen[to] = True\n"
         "                stack.append(to)\n"
         "    return [v for v in range(len(graph)) if seen[v]]\n",
         "    # nodes that can no longer push anything towards the sink\n"
         "    seen = [False] * len(graph)\n"
         "    seen[t] = True\n"
         "    stack = [t]\n"
         "    while stack:\n"
         "        x = stack.pop()\n"
         "        for to, _, rev in graph[x]:\n"
         "            if graph[to][rev][1] > 0 and not seen[to]:\n"
         "                seen[to] = True\n"
         "                stack.append(to)\n"
         "    return [v for v in range(len(graph)) if not seen[v]]\n"),
    ),
    api=r"""
from core import max_flow_min_cut


def evaluate(n, edges, s, t):
    return max_flow_min_cut(n, edges, s, t)
""",
    public=r"""
from api import evaluate


def test_arcs_are_directed():
    edges = [(0, 1, 4), (2, 1, 3), (2, 3, 5), (1, 3, 1)]
    assert evaluate(4, edges, 0, 3) == (1, [0, 1])


def test_parallel_arcs_add_up():
    assert evaluate(2, [(0, 1, 2), (0, 1, 3), (1, 0, 7)], 0, 1) == (5, [0])
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _brute(n, edges, s, t):
    others = [v for v in range(n) if v not in (s, t)]
    best, sides = None, []
    for mask in range(1 << len(others)):
        side = {s} | {others[i] for i in range(len(others)) if mask >> i & 1}
        cut = sum(c for u, v, c in edges if u in side and v not in side)
        if best is None or cut < best:
            best, sides = cut, [side]
        elif cut == best:
            sides.append(side)
    return best, sorted(set.intersection(*sides))


def test_edges():
    assert evaluate(2, [], 0, 1) == (0, [0])
    assert evaluate(3, [(0, 1, 1), (1, 2, 1)], 0, 2) == (1, [0])
    assert evaluate(3, [(0, 1, 2)], 0, 2) == (0, [0, 1])
    assert evaluate(3, [(0, 1, 0), (1, 2, 4)], 0, 2) == (0, [0])
    assert evaluate(3, [(0, 0, 9), (0, 1, 2), (1, 1, 3), (1, 2, 2), (2, 0, 5)], 0, 2) == (2, [0])
    assert evaluate(4, [(0, 1, 5), (1, 2, 1), (2, 3, 5), (3, 0, 5)], 0, 3) == (1, [0, 1])
    assert evaluate(4, [(0, 1, 3), (0, 2, 2), (1, 2, 5), (1, 3, 2), (2, 3, 3)], 0, 3) == (5, [0])
    assert evaluate(3, [(0, 1, 10**9), (0, 1, 10**9), (1, 2, 10**9 + 7)], 0, 2) == (10**9 + 7, [0, 1])
    edges = [(0, 1, 2), (1, 2, 1)]
    evaluate(3, edges, 2, 0)
    assert edges == [(0, 1, 2), (1, 2, 1)]


def test_errors():
    for args in ((2, [], 0, 0), (2, [], 0, 2), (2, [], -1, 1), (2, [(0, 2, 1)], 0, 1),
                 (2, [(0, 1, -1)], 0, 1), (3, [(-1, 1, 1)], 0, 2)):
        with pytest.raises(ValueError):
            evaluate(*args)


def test_invariants():
    rng = random.Random(1101)
    for _ in range(300):
        n = rng.randint(2, 7)
        edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 4))
                 for _ in range(rng.randint(0, 14))]
        s, t = rng.sample(range(n), 2)
        assert evaluate(n, edges, s, t) == _brute(n, edges, s, t), (n, edges, s, t)


def test_stress():
    rng = random.Random(1102)
    n = 220
    edges = []
    for _ in range(1800):
        u, v = rng.randrange(n), rng.randrange(n)
        edges.append((u, v, rng.randint(0, 10**6)))
    flow, side = evaluate(n, edges, 0, n - 1)
    inside = set(side)
    assert side == sorted(inside) and 0 in inside and n - 1 not in inside
    assert sum(c for u, v, c in edges if u in inside and v not in inside) == flow
    shuffled = edges[:]
    rng.shuffle(shuffled)
    assert evaluate(n, shuffled, 0, n - 1) == (flow, side)
    back_flow, back_side = evaluate(n, [(v, u, c) for u, v, c in edges], n - 1, 0)
    assert back_flow == flow and set(back_side).isdisjoint(inside)
""",
)

# ---------------------------------------------------------------------------------------
# 2. Rectangular assignment problem with forbidden cells
# ---------------------------------------------------------------------------------------
_ho(
    "ho_02_hungarian_min_assign",
    "The assignment solver rejects feasible matrices that contain forbidden cells and "
    "mishandles tall matrices. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Minimum-cost assignment on a rectangular matrix

`evaluate(cost)` (in `src/api.py`) solves the assignment problem exactly.

## Input
`cost` is a list of `n` rows; every row has the same number `m` of entries. Entry
`cost[i][j]` is either an `int` (any sign, the cost of pairing row `i` with column `j`)
or `None`, meaning the pair `(i, j)` is forbidden. The input must not be mutated.

## Task
Let `k = min(n, m)`. Choose exactly `k` allowed cells, no two in the same row and no two
in the same column, minimising the sum of their costs. (When `n <= m` every row is
matched; when `n > m` every column is matched and `n - m` rows stay unmatched.)

## Output
- `None` when no such selection of `k` allowed cells exists.
- Otherwise a tuple `(min_cost, assignment)` where `min_cost` is the exact minimum (int)
  and `assignment` is a list of length `n`: `assignment[i]` is the column matched to row
  `i`, or `-1` when row `i` is unmatched. When several optimal selections exist any one
  of them may be returned, but it must be valid (distinct columns, only allowed cells,
  exactly `k` matched rows) and its cost must equal `min_cost`.

Special cases: `evaluate([]) == (0, [])`; a matrix with `m == 0` columns gives
`(0, [-1] * n)`.

## Errors
Raise `ValueError` when the rows do not all have the same length.

## Limits
`n, m <= 80`, `|cost| <= 10**9`. A forbidden cell must never be used, no matter how
expensive the allowed alternatives are. Use exact integer arithmetic.
""",
    core=r"""
def _solve_wide(cost):
    # Potentials method for len(rows) <= len(columns); internally 1-based.
    n = len(cost)
    m = len(cost[0])
    inf = float("inf")
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    owner = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = owner[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while True:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
            if j0 == 0:
                break
    match = [-1] * n
    for j in range(1, m + 1):
        if owner[j]:
            match[owner[j] - 1] = j - 1
    return match


def min_assignment(cost):
    n = len(cost)
    m = len(cost[0]) if n else 0
    for row in cost:
        if len(row) != m:
            raise ValueError("ragged cost matrix")
    if n == 0 or m == 0:
        return 0, [-1] * n
    # A forbidden cell is priced above every selection made of allowed cells only.
    scale = sum(abs(c) for row in cost for c in row if c is not None)
    big = 2 * scale + 1
    dense = [[big if c is None else c for c in row] for row in cost]
    tall = n > m
    if tall:
        dense = [list(column) for column in zip(*dense)]
    match = _solve_wide(dense)
    if tall:
        rows = [-1] * n
        for column, row in enumerate(match):
            rows[row] = column
        match = rows
    total = 0
    for i, j in enumerate(match):
        if j < 0:
            continue
        if cost[i][j] is None:
            return None
        total += cost[i][j]
    return total, match
""",
    bugs=(
        ("    scale = sum(abs(c) for row in cost for c in row if c is not None)\n"
         "    big = 2 * scale + 1\n",
         "    scale = max((abs(c) for row in cost for c in row if c is not None), default=0)\n"
         "    big = scale + 1\n"),
        ("    if tall:\n"
         "        rows = [-1] * n\n"
         "        for column, row in enumerate(match):\n"
         "            rows[row] = column\n"
         "        match = rows\n",
         "    if tall:\n"
         "        match = match + [-1] * (n - m)\n"),
    ),
    api=r"""
from core import min_assignment


def evaluate(cost):
    return min_assignment(cost)
""",
    public=r"""
from api import evaluate


def test_square_matrix():
    assert evaluate([[4, 1, 3], [2, 0, 5], [3, 2, 2]]) == (5, [1, 0, 2])


def test_forbidden_cells_are_never_used():
    cost = [[None, 100, 100], [100, 0, 100], [100, 100, 0]]
    total, match = evaluate(cost)
    assert total == 200
    assert sorted(match) == [0, 1, 2]
    assert sum(cost[i][j] for i, j in enumerate(match)) == 200


def test_infeasible_matrix():
    assert evaluate([[None, 1], [None, 2]]) is None
""",
    hidden=r"""
import random
from itertools import permutations

import pytest

from api import evaluate


def _brute(cost):
    n = len(cost)
    m = len(cost[0]) if n else 0
    best = None
    if n <= m:
        for cols in permutations(range(m), n):
            cells = [cost[i][cols[i]] for i in range(n)]
            if None not in cells and (best is None or sum(cells) < best):
                best = sum(cells)
    else:
        for rows in permutations(range(n), m):
            cells = [cost[rows[j]][j] for j in range(m)]
            if None not in cells and (best is None or sum(cells) < best):
                best = sum(cells)
    return best


def _check(cost, want):
    snapshot = [list(row) for row in cost]
    got = evaluate(cost)
    assert [list(row) for row in cost] == snapshot
    if want is None:
        assert got is None, cost
        return
    assert isinstance(got, tuple) and len(got) == 2, cost
    total, match = got
    n = len(cost)
    m = len(cost[0]) if n else 0
    assert total == want, cost
    assert isinstance(match, list) and len(match) == n
    used = [j for j in match if j != -1]
    assert all(isinstance(j, int) and 0 <= j < m for j in used)
    assert len(used) == len(set(used)) == min(n, m)
    cells = [cost[i][j] for i, j in enumerate(match) if j != -1]
    assert None not in cells and sum(cells) == total


def test_edges():
    assert evaluate([]) == (0, [])
    assert evaluate([[]]) == (0, [-1])
    assert evaluate([[], [], []]) == (0, [-1, -1, -1])
    assert evaluate([[7]]) == (7, [0])
    assert evaluate([[None]]) is None
    assert evaluate([[-5, None]]) == (-5, [0])
    assert evaluate([[3], [1], [2]]) == (1, [-1, 0, -1])
    assert evaluate([[None], [None], [4]]) == (4, [-1, -1, 0])
    assert evaluate([[None, 5], [None, 6], [None, 7]]) is None
    _check([[1, None], [None, 10**9], [0, 0]], 1)
    _check([[10**9, None, 10**9], [None, 10**9, 10**9], [10**9, 10**9, None]], 3 * 10**9)
    _check([[-3, -1], [-2, -4]], -7)
    with pytest.raises(ValueError):
        evaluate([[1, 2], [3]])


def test_invariants():
    rng = random.Random(2201)
    for _ in range(400):
        n, m = rng.randint(1, 5), rng.randint(1, 5)
        hi = rng.choice((3, 30, 1000))
        density = rng.choice((0.0, 0.2, 0.5))
        cost = [[None if rng.random() < density else rng.randint(-hi, hi) for _ in range(m)]
                for _ in range(n)]
        _check(cost, _brute(cost))


def test_stress():
    rng = random.Random(2202)
    for n, m in ((45, 45), (30, 55), (55, 30)):
        k = min(n, m)
        rows = rng.sample(range(n), k)
        cols = rng.sample(range(m), k)
        planted = dict(zip(rows, cols))
        a = [rng.randint(-10**6, 10**6) for _ in range(n)]
        b = [rng.randint(-10**6, 10**6) for _ in range(m)]
        cost = []
        for i in range(n):
            row = []
            for j in range(m):
                if planted.get(i) == j:
                    row.append(0)
                elif rng.random() < 0.15:
                    row.append(None)
                else:
                    row.append(rng.randint(1, 10**6))
            cost.append(row)
        # the planted zero cells form the unique optimum of this matrix
        _check(cost, 0)
        total, match = evaluate(cost)
        assert {i: j for i, j in enumerate(match) if j != -1} == planted
        if n == m:
            shifted = [[None if c is None else c + a[i] + b[j] for j, c in enumerate(row)]
                       for i, row in enumerate(cost)]
            _check(shifted, sum(a) + sum(b))
""",
)

# ---------------------------------------------------------------------------------------
# 3. Bridges, articulation points and biconnected components of a multigraph
# ---------------------------------------------------------------------------------------
_ho(
    "ho_03_tarjan_bridges_bcc",
    "The connectivity report mislabels articulation points and breaks on multigraphs. "
    "Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Bridges, articulation points and biconnected components

`evaluate(n, edges)` (in `src/api.py`) analyses an undirected multigraph.

## Input
- `n`: number of vertices; vertices are `0 .. n-1` (`n` may be 0).
- `edges`: list of `(u, v)` pairs. Edge `i` is `edges[i]` and is identified by its index.
  Parallel edges (the same pair more than once, in either orientation) and self-loops
  (`u == v`) are allowed.

## Output
A dict with exactly three keys:

- `"bridges"`: ascending list of the indices of all bridges. An edge is a bridge when
  deleting that single edge (and nothing else) increases the number of connected
  components. A self-loop is never a bridge, and an edge that has a parallel twin is
  never a bridge.
- `"articulation"`: ascending list of all articulation vertices. A vertex is an
  articulation vertex when deleting it (with its incident edges) leaves more connected
  components among the remaining vertices than the graph had before.
- `"components"`: the vertex-biconnected components (blocks) as a partition of the edge
  indices. Two different non-loop edges belong to the same block exactly when some
  simple cycle contains both (two parallel edges form such a cycle). A non-loop edge on
  no cycle (a bridge) is a block on its own. Every self-loop is a block on its own.
  Each block is an ascending list of edge indices, and the blocks are sorted in
  ascending order of their first (smallest) index. Every edge index appears in exactly
  one block. Isolated vertices produce no block.

Example: `evaluate(4, [(0, 1), (1, 2), (2, 0), (2, 3)])` returns
`{"bridges": [3], "articulation": [2], "components": [[0, 1, 2], [3]]}`.

## Errors
Raise `ValueError` when an endpoint is not in `0 .. n-1`.

## Limits
Up to `10**5` vertices and edges. The graph can be a single long path, so the
implementation must not depend on the interpreter recursion limit.
""",
    core=r"""
def analyse(n, edges):
    adjacency = [[] for _ in range(n)]
    blocks = []
    for index, (u, v) in enumerate(edges):
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("endpoint out of range")
        if u == v:
            blocks.append([index])
            continue
        adjacency[u].append((v, index))
        adjacency[v].append((u, index))

    disc = [0] * n
    low = [0] * n
    timer = 1
    bridges = []
    cut_vertices = set()
    edge_stack = []
    for root in range(n):
        if disc[root]:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        # frame layout: [vertex, edge used to enter it, next adjacency position]
        stack = [[root, -1, 0]]
        while stack:
            frame = stack[-1]
            v, entered_by, position = frame
            if position < len(adjacency[v]):
                frame[2] += 1
                to, index = adjacency[v][position]
                if index == entered_by:
                    continue
                if disc[to] == 0:
                    edge_stack.append(index)
                    disc[to] = low[to] = timer
                    timer += 1
                    stack.append([to, index, 0])
                elif disc[to] < disc[v]:
                    edge_stack.append(index)
                    if disc[to] < low[v]:
                        low[v] = disc[to]
                continue
            stack.pop()
            if not stack:
                break
            parent = stack[-1][0]
            if low[v] < low[parent]:
                low[parent] = low[v]
            if low[v] > disc[parent]:
                bridges.append(entered_by)
            if low[v] >= disc[parent]:
                if parent != root:
                    cut_vertices.add(parent)
                else:
                    root_children += 1
                block = []
                while True:
                    index = edge_stack.pop()
                    block.append(index)
                    if index == entered_by:
                        break
                blocks.append(sorted(block))
        if root_children >= 2:
            cut_vertices.add(root)
    return {
        "bridges": sorted(bridges),
        "articulation": sorted(cut_vertices),
        "components": sorted(blocks),
    }
""",
    bugs=(
        ("                to, index = adjacency[v][position]\n                if index == entered_by:\n",
         "                to, index = adjacency[v][position]\n"
         "                if len(stack) > 1 and to == stack[-2][0]:\n"),
        ("                if parent != root:\n"
         "                    cut_vertices.add(parent)\n"
         "                else:\n"
         "                    root_children += 1\n",
         "                cut_vertices.add(parent)\n"),
        ("            blocks.append([index])\n            continue\n",
         "            continue\n"),
    ),
    api=r"""
from core import analyse


def evaluate(n, edges):
    return analyse(n, edges)
""",
    public=r"""
from api import evaluate


def test_path_graph():
    assert evaluate(3, [(0, 1), (1, 2)]) == {
        "bridges": [0, 1], "articulation": [1], "components": [[0], [1]]}


def test_triangle_with_tail():
    assert evaluate(4, [(0, 1), (1, 2), (2, 0), (2, 3)]) == {
        "bridges": [3], "articulation": [2], "components": [[0, 1, 2], [3]]}
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _labels(size, pairs, skip_vertex=None):
    parent = list(range(size))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a != skip_vertex and b != skip_vertex:
            parent[find(a)] = find(b)
    return [find(x) for x in range(size)]


def _count(n, edges, skip_edge=None, skip_vertex=None):
    pairs = [e for i, e in enumerate(edges) if i != skip_edge]
    labels = _labels(n, pairs, skip_vertex)
    return len({labels[v] for v in range(n) if v != skip_vertex})


def _brute(n, edges):
    base = _count(n, edges)
    bridges = [i for i in range(len(edges)) if _count(n, edges, skip_edge=i) > base]
    cuts = [x for x in range(n) if _count(n, edges, skip_vertex=x) > base]
    # subdivide every edge; two edges share a block iff no single vertex separates
    # their midpoints
    pairs = []
    for i, (u, v) in enumerate(edges):
        pairs.append((u, n + i))
        pairs.append((v, n + i))
    signature = [[] for _ in edges]
    for x in range(n):
        labels = _labels(n + len(edges), pairs, skip_vertex=x)
        for i in range(len(edges)):
            signature[i].append(labels[n + i])
    groups = {}
    for i, sig in enumerate(signature):
        groups.setdefault(tuple(sig), []).append(i)
    return {"bridges": bridges, "articulation": cuts, "components": sorted(groups.values())}


def test_edges():
    empty = {"bridges": [], "articulation": [], "components": []}
    assert evaluate(0, []) == empty
    assert evaluate(5, []) == empty
    assert evaluate(2, [(0, 1), (1, 0)]) == {
        "bridges": [], "articulation": [], "components": [[0, 1]]}
    assert evaluate(1, [(0, 0)]) == {"bridges": [], "articulation": [], "components": [[0]]}
    assert evaluate(3, [(0, 1), (1, 1), (1, 2), (2, 1)]) == {
        "bridges": [0], "articulation": [1], "components": [[0], [1], [2, 3]]}
    assert evaluate(5, [(3, 4), (4, 4), (0, 1)]) == {
        "bridges": [0, 2], "articulation": [], "components": [[0], [1], [2]]}
    # two triangles glued at vertex 2, reached from a non-root direction
    assert evaluate(5, [(4, 3), (3, 2), (2, 4), (2, 1), (1, 0), (0, 2)]) == {
        "bridges": [], "articulation": [2], "components": [[0, 1, 2], [3, 4, 5]]}
    assert evaluate(3, [(0, 1), (0, 2)]) == {
        "bridges": [0, 1], "articulation": [0], "components": [[0], [1]]}
    for bad in ([(0, 3)], [(-1, 0)], [(0, 1), (3, 3)]):
        with pytest.raises(ValueError):
            evaluate(3, bad)


def test_invariants():
    rng = random.Random(3301)
    for _ in range(350):
        n = rng.randint(1, 7)
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 10))]
        assert evaluate(n, edges) == _brute(n, edges), (n, edges)


def test_stress():
    n = 12000
    path = [(i + 1, i) for i in range(n - 1)]
    out = evaluate(n, path)
    assert out["bridges"] == list(range(n - 1))
    assert out["articulation"] == list(range(1, n - 1))
    assert out["components"] == [[i] for i in range(n - 1)]
    ring = path + [(0, n - 1)]
    out = evaluate(n, ring)
    assert out == {"bridges": [], "articulation": [], "components": [list(range(n))]}
    doubled = path + path
    out = evaluate(n, doubled)
    assert out["bridges"] == [] and out["articulation"] == list(range(1, n - 1))
    assert out["components"] == [[i, i + n - 1] for i in range(n - 1)]
""",
)

# ---------------------------------------------------------------------------------------
# 4. Minimum spanning arborescence (Chu-Liu / Edmonds)
# ---------------------------------------------------------------------------------------
_ho(
    "ho_04_edmonds_arborescence",
    "The minimum arborescence weight is wrong whenever the cheapest incoming arcs form a "
    "cycle. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Minimum-weight spanning arborescence

`evaluate(n, edges, root)` (in `src/api.py`) works on a directed weighted multigraph.

## Input
- `n >= 1`: number of vertices `0 .. n-1`.
- `edges`: list of `(u, v, w)` triples: an arc from `u` to `v` with integer weight `w`
  (negative, zero and positive weights are all allowed). Parallel arcs are allowed.
  Self-loops (`u == v`) are allowed and can never be part of an arborescence.
- `root`: the root vertex.

The input must not be mutated.

## Output
A spanning arborescence rooted at `root` is a set of `n - 1` arcs such that every
vertex other than `root` has exactly one chosen incoming arc and every vertex is
reachable from `root` along chosen arcs (arcs entering `root` are never chosen).

Return the minimum possible total weight (an `int`) of a spanning arborescence, or
`None` when no spanning arborescence exists (some vertex cannot be reached from
`root`). For `n == 1` the answer is `0`.

Example: `evaluate(3, [(0, 1, 10), (0, 2, 10), (1, 2, 1), (2, 1, 1)], 0) == 11`
(the two weight-1 arcs form a cycle, so only one of them can be used).

## Errors
Raise `ValueError` when `root` or an arc endpoint is not in `0 .. n-1`.

## Limits
`n <= 300`, up to 5000 arcs, `|w| <= 10**9`.
""",
    core=r"""
def min_arborescence(n, edges, root):
    if not 0 <= root < n:
        raise ValueError("root out of range")
    arcs = []
    for u, v, w in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("arc endpoint out of range")
        if u != v:
            arcs.append((u, v, w))
    total = 0
    while True:
        # cheapest incoming arc of every non-root vertex
        best = [None] * n
        source = [0] * n
        for u, v, w in arcs:
            if v != root and (best[v] is None or w < best[v]):
                best[v] = w
                source[v] = u
        for v in range(n):
            if v != root and best[v] is None:
                return None
        best[root] = 0
        group = [-1] * n
        mark = [-1] * n
        groups = 0
        for v in range(n):
            total += best[v]
            x = v
            while x != root and mark[x] != v and group[x] == -1:
                mark[x] = v
                x = source[x]
            if x != root and group[x] == -1:
                # the walk closed a new cycle through x: contract it
                y = source[x]
                while y != x:
                    group[y] = groups
                    y = source[y]
                group[x] = groups
                groups += 1
        if groups == 0:
            return total
        for v in range(n):
            if group[v] == -1:
                group[v] = groups
                groups += 1
        arcs = [(group[u], group[v], w - best[v]) for u, v, w in arcs if group[u] != group[v]]
        root = group[root]
        n = groups
""",
    bugs=(
        ("        arcs = [(group[u], group[v], w - best[v]) for u, v, w in arcs if group[u] != group[v]]\n",
         "        arcs = [(group[u], group[v], w) for u, v, w in arcs if group[u] != group[v]]\n"),
        ("            if v != root and (best[v] is None or w < best[v]):\n",
         "            if v != root and (not best[v] or w < best[v]):\n"),
    ),
    api=r"""
from core import min_arborescence


def evaluate(n, edges, root):
    return min_arborescence(n, edges, root)
""",
    public=r"""
from api import evaluate


def test_acyclic_choice():
    edges = [(0, 1, 2), (0, 2, 5), (1, 2, 1), (2, 3, 4), (1, 3, 7)]
    assert evaluate(4, edges, 0) == 7


def test_cheap_cycle_must_be_broken():
    assert evaluate(3, [(0, 1, 10), (0, 2, 10), (1, 2, 1), (2, 1, 1)], 0) == 11


def test_unreachable_vertex():
    assert evaluate(3, [(0, 1, 1), (2, 1, 1)], 0) is None
""",
    hidden=r"""
import random
from itertools import product

import pytest

from api import evaluate


def _brute(n, edges, root):
    incoming = [[] for _ in range(n)]
    for u, v, w in edges:
        if u != v and v != root:
            incoming[v].append((u, w))
    others = [v for v in range(n) if v != root]
    if any(not incoming[v] for v in others):
        return None
    best = None
    for choice in product(*(incoming[v] for v in others)):
        parent = {v: choice[i][0] for i, v in enumerate(others)}
        ok = True
        for v in others:
            x, steps = v, 0
            while x != root and steps <= n:
                x = parent[x]
                steps += 1
            if x != root:
                ok = False
                break
        if ok:
            weight = sum(c[1] for c in choice)
            if best is None or weight < best:
                best = weight
    return best


def test_edges():
    assert evaluate(1, [], 0) == 0
    assert evaluate(1, [(0, 0, -5)], 0) == 0
    assert evaluate(2, [], 0) is None
    assert evaluate(2, [(1, 0, 3)], 0) is None
    assert evaluate(2, [(0, 1, 7), (0, 1, -2), (0, 1, 4), (1, 1, -100)], 0) == -2
    assert evaluate(3, [(0, 1, 0), (0, 1, 5), (1, 2, 0), (0, 2, 3)], 0) == 0
    assert evaluate(3, [(1, 0, 1), (1, 2, 2), (2, 0, -9), (0, 2, 5)], 1) == -7
    assert evaluate(4, [(0, 1, 1), (2, 3, 1), (3, 2, 1)], 0) is None
    # nested cycles: 1 <-> 2 cheap, and the contracted pair cycles with 3
    edges = [(0, 1, 20), (1, 2, 1), (2, 1, 1), (2, 3, 2), (3, 1, 2), (0, 3, 30), (3, 2, 9)]
    assert evaluate(4, edges, 0) == 23
    assert evaluate(4, edges, 0) == 23 and len(edges) == 7
    for args in ((2, [(0, 2, 1)], 0), (2, [(-1, 1, 1)], 0), (2, [(0, 1, 1)], 2), (2, [], -1)):
        with pytest.raises(ValueError):
            evaluate(*args)


def test_invariants():
    rng = random.Random(4401)
    for _ in range(400):
        n = rng.randint(1, 5)
        lo = rng.choice((0, -4))
        edges = [(rng.randrange(n), rng.randrange(n), rng.randint(lo, 6))
                 for _ in range(rng.randint(0, 9))]
        root = rng.randrange(n)
        assert evaluate(n, edges, root) == _brute(n, edges, root), (n, edges, root)


def test_stress():
    rng = random.Random(4402)
    n = 160
    order = list(range(n))
    rng.shuffle(order)
    root = order[0]
    shift = [rng.randint(-1000, 1000) for _ in range(n)]
    edges = []
    for i in range(1, n):
        edges.append((order[rng.randrange(i)], order[i], shift[order[i]]))
    for _ in range(1500):
        u, v = rng.randrange(n), rng.randrange(n)
        edges.append((u, v, rng.randint(1, 500) + shift[v]))
    rng.shuffle(edges)
    want = sum(shift[v] for v in range(n) if v != root)
    assert evaluate(n, edges, root) == want
    assert evaluate(n, [(u, v, w + 7) for u, v, w in edges], root) == want + 7 * (n - 1)
    # a big cheap ring that has to be opened exactly once
    ring = [(i, i % 150 + 1, 1) for i in range(1, 151)] + [(0, 75, 1000)]
    assert evaluate(151, ring, 0) == 1000 + 149
""",
)

# ---------------------------------------------------------------------------------------
# 5. Lexicographically smallest Eulerian trail
# ---------------------------------------------------------------------------------------
_ho(
    "ho_05_eulerian_trail_lex",
    "The route planner returns Eulerian trails that are not the lexicographically "
    "smallest one and accepts graphs without any trail. Repair src/core.py so that "
    "evaluate() satisfies docs/spec.md.",
    spec=r"""
# Lexicographically smallest Eulerian trail

`evaluate(n, edges)` (in `src/api.py`) works on a directed multigraph.

## Input
- `n`: number of vertices `0 .. n-1`.
- `edges`: list of `(u, v)` pairs, each a directed edge `u -> v`. Parallel edges and
  self-loops are allowed. Vertices without any edge are simply ignored.

The input must not be mutated.

## Output
An Eulerian trail is a sequence of vertices `[v0, v1, ..., vm]` (`m = len(edges)`) such
that the `m` consecutive pairs `(v[i], v[i+1])` are exactly the edges of the graph, each
edge used exactly once (parallel edges are distinct edges and each is used once). The
trail may be closed (`v0 == vm`) or open, and it may start at any vertex.

- When `edges` is empty return `[]`.
- When no Eulerian trail exists return `None`.
- Otherwise return the lexicographically smallest Eulerian trail, comparing the vertex
  sequences as Python lists. This minimum is taken over all Eulerian trails, including
  the choice of the start vertex.

Examples: `evaluate(4, [(0, 2), (2, 0), (0, 1), (1, 0)]) == [0, 1, 0, 2, 0]` and
`evaluate(3, [(2, 0), (0, 1), (1, 2), (2, 1)]) == [2, 0, 1, 2, 1]` (every trail of that
graph has to start at vertex 2).

## Errors
Raise `ValueError` when an endpoint is not in `0 .. n-1`.

## Limits
Up to `10**5` edges; the implementation must not depend on the recursion limit.
""",
    core=r"""
def euler_trail(n, edges):
    m = len(edges)
    out = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("endpoint out of range")
        out[u].append(v)
        indegree[v] += 1
    if m == 0:
        return []
    starts = []
    ends = []
    for v in range(n):
        surplus = len(out[v]) - indegree[v]
        if surplus == 1:
            starts.append(v)
        elif surplus == -1:
            ends.append(v)
        elif surplus != 0:
            return None
    if len(starts) > 1 or len(starts) != len(ends):
        return None
    if starts:
        start = starts[0]
    else:
        start = min(v for v in range(n) if out[v])
    for targets in out:
        # consumed from the back, so the smallest target is taken first
        targets.sort(reverse=True)
    stack = [start]
    trail = []
    while stack:
        v = stack[-1]
        if out[v]:
            stack.append(out[v].pop())
        else:
            trail.append(stack.pop())
    if len(trail) != m + 1:
        return None
    trail.reverse()
    return trail
""",
    bugs=(
        ("        targets.sort(reverse=True)\n", "        targets.sort()\n"),
        ("    if len(trail) != m + 1:\n        return None\n", ""),
        ("        elif surplus != 0:\n            return None\n", ""),
    ),
    api=r"""
from core import euler_trail


def evaluate(n, edges):
    return euler_trail(n, edges)
""",
    public=r"""
from api import evaluate


def test_open_trail_starts_at_the_surplus_vertex():
    assert evaluate(3, [(2, 0), (0, 1), (1, 2), (2, 1)]) == [2, 0, 1, 2, 1]


def test_circuit_prefers_small_vertices():
    assert evaluate(4, [(0, 2), (2, 0), (0, 1), (1, 0)]) == [0, 1, 0, 2, 0]


def test_unbalanced_graph_has_no_trail():
    assert evaluate(3, [(0, 1), (0, 2)]) is None
""",
    hidden=r"""
import random
from collections import Counter

import pytest

from api import evaluate


def _brute(n, edges):
    m = len(edges)
    if m == 0:
        return []
    remaining = Counter(edges)
    trail = []

    def extend(v):
        trail.append(v)
        if len(trail) == m + 1:
            return True
        for to in range(n):
            if remaining[(v, to)]:
                remaining[(v, to)] -= 1
                if extend(to):
                    return True
                remaining[(v, to)] += 1
        trail.pop()
        return False

    for start in range(n):
        if extend(start):
            return trail
    return None


def test_edges():
    assert evaluate(0, []) == []
    assert evaluate(4, []) == []
    assert evaluate(1, [(0, 0), (0, 0)]) == [0, 0, 0]
    assert evaluate(6, [(3, 4), (4, 3)]) == [3, 4, 3]
    assert evaluate(6, [(5, 2)]) == [5, 2]
    assert evaluate(4, [(0, 1), (1, 0), (2, 3), (3, 2)]) is None
    assert evaluate(3, [(0, 1), (1, 0), (2, 2)]) is None
    assert evaluate(2, [(0, 1), (0, 1)]) is None
    assert evaluate(2, [(0, 1), (0, 1), (0, 1), (0, 1), (1, 0), (1, 0)]) is None
    assert evaluate(4, [(0, 1), (2, 3)]) is None
    assert evaluate(3, [(1, 1), (1, 0), (0, 1), (1, 2)]) == [1, 0, 1, 1, 2]
    assert evaluate(3, [[0, 1], [1, 2], [2, 0]]) == [0, 1, 2, 0]
    assert evaluate(4, [(0, 3), (3, 0), (0, 1), (1, 2), (2, 0), (0, 0)]) == [0, 0, 1, 2, 0, 3, 0]
    edges = [(1, 0), (0, 1)]
    assert evaluate(2, edges) == [0, 1, 0] and edges == [(1, 0), (0, 1)]
    for bad in ([(0, 2)], [(-1, 0)]):
        with pytest.raises(ValueError):
            evaluate(2, bad)


def test_invariants():
    rng = random.Random(5501)
    seen_trails = 0
    for _ in range(600):
        n = rng.randint(1, 5)
        if rng.random() < 0.6:
            # random walk, so a trail certainly exists
            v = rng.randrange(n)
            edges = []
            for _ in range(rng.randint(0, 7)):
                to = rng.randrange(n)
                edges.append((v, to))
                v = to
            rng.shuffle(edges)
        else:
            edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 7))]
        want = _brute(n, edges)
        seen_trails += bool(want)
        assert evaluate(n, edges) == want, (n, edges)
    assert seen_trails > 200


def test_stress():
    rng = random.Random(5502)
    n = 400
    edges = []
    v = 7
    for _ in range(30000):
        to = rng.randrange(n)
        edges.append((v, to))
        v = to
    edges.append((v, 7))
    rng.shuffle(edges)
    trail = evaluate(n, edges)
    assert len(trail) == len(edges) + 1 and trail[0] == trail[-1] == 0
    assert Counter(zip(trail, trail[1:])) == Counter(edges)
    assert trail[1] == min(b for a, b in edges if a == 0)
    chain = [(i, i + 1) for i in range(60000)]
    assert evaluate(60001, chain[::-1]) == list(range(60001))
""",
)

# ---------------------------------------------------------------------------------------
# 6. Multi-pattern matching (Aho-Corasick)
# ---------------------------------------------------------------------------------------
_ho(
    "ho_06_aho_corasick_overlap",
    "The multi-pattern scanner drops matches that end inside longer matches and "
    "mishandles duplicate patterns. Repair src/core.py so that evaluate() satisfies "
    "docs/spec.md.",
    spec=r"""
# Multi-pattern matcher

`evaluate(patterns, text, mode="all")` (in `src/api.py`) finds occurrences of several
patterns in one text.

## Input
- `patterns`: list of non-empty strings. The same string may appear several times; every
  list position is its own pattern, identified by its index.
- `text`: the string to scan (may be empty).
- `mode`: `"all"`, `"count"` or `"leftmost_longest"`.

An occurrence of pattern `k` at `start` means
`text[start:start + len(patterns[k])] == patterns[k]`. Occurrences may overlap and nest
in any way; matching is case-sensitive and works on arbitrary Unicode characters.

## Output
- `mode="all"`: the list of `(start, k)` tuples for every occurrence of every pattern,
  sorted ascending (by `start`, then by `k`). Duplicate pattern strings report one tuple
  per index.
- `mode="count"`: a list with one integer per pattern: its number of (possibly
  overlapping) occurrences.
- `mode="leftmost_longest"`: a list of non-overlapping `(start, k)` tuples chosen by
  this procedure, starting with `pos = 0`:
  1. among all occurrences with `start >= pos` take the smallest `start`; stop when
     there is none;
  2. among the occurrences at that `start` take the longest pattern; if several indices
     hold that same longest string take the smallest index `k`;
  3. append `(start, k)`, set `pos = start + len(patterns[k])` and repeat.

Examples:
- `evaluate(["he", "she", "his", "hers"], "ushers") == [(1, 1), (2, 0), (2, 3)]`
- `evaluate(["a", "aa", "a"], "aaa", mode="count") == [3, 2, 3]`
- `evaluate(["ab", "abc", "bc", "c"], "abcab", mode="leftmost_longest") == [(0, 1), (3, 0)]`

## Errors
Raise `ValueError` when a pattern is the empty string or `mode` is not one of the three
names. An empty pattern list is valid (`[]` for every mode).

## Limits
The total pattern length and the text length can each reach `10**5`; the scan must be
linear in the text length plus the number of reported occurrences.
""",
    core=r"""
from collections import deque


class Automaton:
    def __init__(self, patterns):
        self.patterns = list(patterns)
        self.goto = [{}]
        self.fail = [0]
        self.out = [[]]      # indices of the patterns ending exactly at a node
        self.link = [0]      # nearest proper suffix node that has an output (0 = none)
        for index, pattern in enumerate(self.patterns):
            if not isinstance(pattern, str) or pattern == "":
                raise ValueError("patterns must be non-empty strings")
            node = 0
            for ch in pattern:
                nxt = self.goto[node].get(ch)
                if nxt is None:
                    nxt = len(self.goto)
                    self.goto[node][ch] = nxt
                    self.goto.append({})
                    self.fail.append(0)
                    self.out.append([])
                    self.link.append(0)
                node = nxt
            self.out[node].append(index)
        queue = deque(self.goto[0].values())
        while queue:
            node = queue.popleft()
            for ch, nxt in self.goto[node].items():
                f = self.fail[node]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                target = self.goto[f].get(ch, 0)
                self.fail[nxt] = target
                self.link[nxt] = target if self.out[target] else self.link[target]
                queue.append(nxt)

    def occurrences(self, text):
        found = []
        node = 0
        for position, ch in enumerate(text):
            while node and ch not in self.goto[node]:
                node = self.fail[node]
            node = self.goto[node].get(ch, 0)
            hit = node if self.out[node] else self.link[node]
            while hit:
                for index in self.out[hit]:
                    found.append((position - len(self.patterns[index]) + 1, index))
                hit = self.link[hit]
        found.sort()
        return found


def find_all(patterns, text):
    return Automaton(patterns).occurrences(text)


def count_all(patterns, text):
    counts = [0] * len(patterns)
    for _, index in Automaton(patterns).occurrences(text):
        counts[index] += 1
    return counts


def leftmost_longest(patterns, text):
    best = {}
    for start, index in Automaton(patterns).occurrences(text):
        current = best.get(start)
        if current is None or len(patterns[index]) > len(patterns[current]):
            best[start] = index
    chosen = []
    pos = 0
    for start in sorted(best):
        if start >= pos:
            index = best[start]
            chosen.append((start, index))
            pos = start + len(patterns[index])
    return chosen
""",
    bugs=(
        ("                hit = self.link[hit]\n", "                break\n"),
        ("            self.out[node].append(index)\n", "            self.out[node] = [index]\n"),
        ("len(patterns[index]) > len(patterns[current]):", "len(patterns[index]) >= len(patterns[current]):"),
        ("        if start >= pos:\n", "        if start > pos or not chosen:\n"),
    ),
    api=r"""
from core import count_all, find_all, leftmost_longest


def evaluate(patterns, text, mode="all"):
    if mode == "all":
        return find_all(patterns, text)
    if mode == "count":
        return count_all(patterns, text)
    if mode == "leftmost_longest":
        return leftmost_longest(patterns, text)
    raise ValueError(f"unknown mode: {mode!r}")
""",
    public=r"""
from api import evaluate


def test_nested_matches_are_reported():
    assert evaluate(["he", "she", "his", "hers"], "ushers") == [(1, 1), (2, 0), (2, 3)]


def test_counts_with_duplicate_patterns():
    assert evaluate(["a", "aa", "a"], "aaa", mode="count") == [3, 2, 3]


def test_leftmost_longest():
    assert evaluate(["ab", "abc", "bc", "c"], "abcab", mode="leftmost_longest") == [(0, 1), (3, 0)]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _naive_all(patterns, text):
    return sorted((i, k) for k, p in enumerate(patterns)
                  for i in range(len(text) - len(p) + 1) if text.startswith(p, i))


def _naive_leftmost(patterns, text):
    chosen, pos = [], 0
    while True:
        pick = None
        for start in range(pos, len(text)):
            here = [(-len(p), k) for k, p in enumerate(patterns) if text.startswith(p, start)]
            if here:
                size, k = min(here)
                pick = (start, k)
                pos = start - size
                break
        if pick is None:
            return chosen
        chosen.append(pick)


def test_edges():
    for mode, empty in (("all", []), ("count", []), ("leftmost_longest", [])):
        assert evaluate([], "abc", mode=mode) == empty
    assert evaluate(["a"], "") == []
    assert evaluate(["a", "b"], "", mode="count") == [0, 0]
    assert evaluate(["abc", "bc", "c", "bc"], "abc") == [(0, 0), (1, 1), (1, 3), (2, 2)]
    assert evaluate(["abcd", "bc", "c"], "abcxbcd") == [(1, 1), (2, 2), (4, 1), (5, 2)]
    assert evaluate(["aa"], "aaaa") == [(0, 0), (1, 0), (2, 0)]
    assert evaluate(["ab", "ab"], "abab", mode="leftmost_longest") == [(0, 0), (2, 0)]
    assert evaluate(["b", "ab", "abab"], "ababab", mode="leftmost_longest") == [(0, 2), (4, 1)]
    assert evaluate(["bcd", "abc"], "abcd", mode="leftmost_longest") == [(0, 1)]
    assert evaluate(["A", "a"], "aA") == [(0, 1), (1, 0)]
    assert evaluate(["\u00e9\u00e9", "\u00e9"], "x\u00e9\u00e9", mode="count") == [1, 2]
    result = evaluate(["x"], "xx")
    assert isinstance(result, list) and all(isinstance(item, tuple) for item in result)
    with pytest.raises(ValueError):
        evaluate(["a", ""], "abc")
    with pytest.raises(ValueError):
        evaluate(["a"], "abc", mode="first")


def test_invariants():
    rng = random.Random(6601)
    for _ in range(400):
        alphabet = rng.choice(("ab", "abc"))
        patterns = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4)))
                    for _ in range(rng.randint(1, 6))]
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        want = _naive_all(patterns, text)
        assert evaluate(patterns, text) == want, (patterns, text)
        counts = [0] * len(patterns)
        for _, k in want:
            counts[k] += 1
        assert evaluate(patterns, text, mode="count") == counts, (patterns, text)
        assert evaluate(patterns, text, mode="leftmost_longest") == _naive_leftmost(patterns, text), (
            patterns, text)


def test_stress():
    rng = random.Random(6602)
    text = "".join(rng.choice("abcd") for _ in range(15000))
    patterns = ["".join(rng.choice("abcd") for _ in range(rng.randint(3, 9))) for _ in range(250)]
    patterns += patterns[:20] + [text[100:160], text[5000:5200], text[-40:]]
    counts = evaluate(patterns, text, mode="count")
    for k, pattern in enumerate(patterns):
        total, at = 0, text.find(pattern)
        while at != -1:
            total += 1
            at = text.find(pattern, at + 1)
        assert counts[k] == total
    everything = evaluate(patterns, text)
    assert len(everything) == sum(counts) and everything == sorted(everything)
    picked = evaluate(patterns, text, mode="leftmost_longest")
    lookup = set(everything)
    end = 0
    for start, k in picked:
        assert start >= end and (start, k) in lookup
        end = start + len(patterns[k])
    assert picked[0][0] == everything[0][0]
""",
)

# ---------------------------------------------------------------------------------------
# 7. Suffix array, LCP array, distinct substrings
# ---------------------------------------------------------------------------------------
_ho(
    "ho_07_suffix_array_lcp",
    "Suffix-array based substring statistics are wrong for repetitive strings. Repair "
    "src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Suffix array, LCP array and distinct substrings

`evaluate(s, queries)` (in `src/api.py`) analyses the string `s` (length `n`, any
characters, compared by code point; `s` may be empty).

## Output
A dict with exactly these keys:

- `"sa"`: the suffix array: the list of all start positions `0 .. n-1`, ordered so that
  the suffixes `s[sa[0]:] < s[sa[1]:] < ...` are in strictly increasing lexicographic
  order (a proper prefix is smaller than the longer string, as in Python).
- `"lcp"`: a list of length `n` where `lcp[0] == 0` and, for `i >= 1`, `lcp[i]` is the
  length of the longest common prefix of the suffixes starting at `sa[i-1]` and `sa[i]`.
- `"distinct"`: the number of distinct non-empty substrings of `s`.
- `"kth"`: a list with one entry per element of `queries`. For a query `k` (an int) the
  entry is the `k`-th (0-indexed) element of the ascending lexicographic list of all
  distinct non-empty substrings of `s`, or `None` when `k < 0` or `k >= distinct`.

Example: `evaluate("banana", [0, 3, 14, 15])` returns
`{"sa": [5, 3, 1, 0, 4, 2], "lcp": [0, 1, 3, 0, 0, 2], "distinct": 15,
"kth": ["a", "anan", "nana", None]}`.

For the empty string: `{"sa": [], "lcp": [], "distinct": 0, "kth": [None, ...]}`.

## Limits
`n <= 20000` and up to `10**4` queries. Building the arrays must take
`O(n log^2 n)` time or better (sorting whole suffixes directly is too slow for
strings such as `"a" * 20000`), and every query must be answered without enumerating
substrings.
""",
    core=r"""
from bisect import bisect_right


def suffix_array(s):
    n = len(s)
    if n == 0:
        return []
    alphabet = {ch: i for i, ch in enumerate(sorted(set(s)))}
    rank = [alphabet[ch] for ch in s]
    sa = list(range(n))
    k = 1
    while True:
        # sort by the first 2k characters: (rank of first half, rank of second half)
        key = [(rank[i], rank[i + k] if i + k < n else -1) for i in range(n)]
        sa.sort(key=key.__getitem__)
        fresh = [0] * n
        for pos in range(1, n):
            fresh[sa[pos]] = fresh[sa[pos - 1]] + (key[sa[pos]] != key[sa[pos - 1]])
        rank = fresh
        if rank[sa[-1]] == n - 1 or k >= n:
            break
        k *= 2
    return sa


def lcp_array(s, sa):
    n = len(s)
    rank = [0] * n
    for pos, start in enumerate(sa):
        rank[start] = pos
    lcp = [0] * n
    h = 0
    for i in range(n):
        if rank[i] == 0:
            h = 0
            continue
        j = sa[rank[i] - 1]
        while i + h < n and j + h < n and s[i + h] == s[j + h]:
            h += 1
        lcp[rank[i]] = h
        if h:
            h -= 1
    return lcp


def analyse(s, queries):
    n = len(s)
    sa = suffix_array(s)
    lcp = lcp_array(s, sa)
    # suffix sa[pos] contributes its prefixes longer than lcp[pos] as new substrings
    running = []
    total = 0
    for pos in range(n):
        total += n - sa[pos] - lcp[pos]
        running.append(total)
    answers = []
    for k in queries:
        if not 0 <= k < total:
            answers.append(None)
            continue
        pos = bisect_right(running, k)
        before = running[pos - 1] if pos else 0
        length = lcp[pos] + (k - before) + 1
        answers.append(s[sa[pos]:sa[pos] + length])
    return {"sa": sa, "lcp": lcp, "distinct": total, "kth": answers}
""",
    bugs=(
        ("        key = [(rank[i], rank[i + k] if i + k < n else -1) for i in range(n)]\n",
         "        key = [(rank[i], rank[(i + k) % n]) for i in range(n)]\n"),
        ("        lcp[rank[i]] = h\n", "        lcp[rank[i] - 1] = h\n"),
        ("        length = lcp[pos] + (k - before) + 1\n", "        length = lcp[pos] + (k - before)\n"),
        ("        if not 0 <= k < total:\n", "        if k >= total:\n"),
    ),
    api=r"""
from core import analyse


def evaluate(s, queries):
    return analyse(s, queries)
""",
    public=r"""
from api import evaluate


def test_banana_arrays():
    out = evaluate("banana", [])
    assert out["sa"] == [5, 3, 1, 0, 4, 2]
    assert out["lcp"] == [0, 1, 3, 0, 0, 2]
    assert out["distinct"] == 15


def test_kth_distinct_substring():
    out = evaluate("abab", [0, 1, 2, 6, 7])
    assert out["distinct"] == 7
    assert out["kth"] == ["a", "ab", "aba", "bab", None]
""",
    hidden=r"""
import random

from api import evaluate


def _brute(s, queries):
    n = len(s)
    sa = sorted(range(n), key=lambda i: s[i:])
    lcp = [0] * n
    for i in range(1, n):
        a, b = s[sa[i - 1]:], s[sa[i]:]
        h = 0
        while h < len(a) and h < len(b) and a[h] == b[h]:
            h += 1
        lcp[i] = h
    subs = sorted({s[i:j] for i in range(n) for j in range(i + 1, n + 1)})
    kth = [subs[k] if 0 <= k < len(subs) else None for k in queries]
    return {"sa": sa, "lcp": lcp, "distinct": len(subs), "kth": kth}


def test_edges():
    assert evaluate("", [0, -1, 5]) == {"sa": [], "lcp": [], "distinct": 0, "kth": [None, None, None]}
    assert evaluate("z", [0, 1, -1]) == {"sa": [0], "lcp": [0], "distinct": 1, "kth": ["z", None, None]}
    assert evaluate("banana", [0, 3, 14, 15]) == {
        "sa": [5, 3, 1, 0, 4, 2], "lcp": [0, 1, 3, 0, 0, 2], "distinct": 15,
        "kth": ["a", "anan", "nana", None]}
    assert evaluate("aaaa", [3, 0, 4, -2]) == {
        "sa": [3, 2, 1, 0], "lcp": [0, 1, 2, 3], "distinct": 4, "kth": ["aaaa", "a", None, None]}
    out = evaluate("abab", list(range(-1, 8)))
    assert out["sa"] == [2, 0, 3, 1] and out["lcp"] == [0, 2, 0, 1]
    assert out["kth"] == [None, "a", "ab", "aba", "abab", "b", "ba", "bab", None]
    assert evaluate("bB\u00e9a", [])["sa"] == [1, 3, 0, 2]
    assert evaluate("abcabcabc", [])["sa"] == [6, 3, 0, 7, 4, 1, 8, 5, 2]


def test_invariants():
    rng = random.Random(7701)
    for _ in range(300):
        alphabet = rng.choice(("a", "ab", "ab", "abc", "abcd"))
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 13)))
        if rng.random() < 0.3:
            s = s[:4] * rng.randint(1, 4)
        queries = [rng.randint(-2, 100) for _ in range(6)] + list(range(8))
        assert evaluate(s, queries) == _brute(s, queries), s


def test_stress():
    n = 3000
    out = evaluate("a" * n, [0, n - 1, n, 1234])
    assert out["sa"] == list(range(n - 1, -1, -1)) and out["lcp"] == list(range(n))
    assert out["distinct"] == n and out["kth"] == ["a", "a" * n, None, "a" * 1235]
    rng = random.Random(7702)
    s = "".join(rng.choice("ab") for _ in range(2500)) + "ab" * 400
    n = len(s)
    queries = sorted(rng.randrange(n * n // 4) for _ in range(300))
    out = evaluate(s, queries)
    sa, lcp = out["sa"], out["lcp"]
    assert sorted(sa) == list(range(n)) and lcp[0] == 0
    for i in range(1, n):
        a, b, h = sa[i - 1], sa[i], lcp[i]
        assert s[a:a + h] == s[b:b + h]
        assert a + h == n or (b + h < n and s[a + h] < s[b + h])
    assert out["distinct"] == n * (n + 1) // 2 - sum(lcp)
    answers = out["kth"]
    assert all(x is not None and x in s for x in answers)
    for (k1, x1), (k2, x2) in zip(zip(queries, answers), zip(queries[1:], answers[1:])):
        assert (x1 < x2) if k1 < k2 else (x1 == x2)
""",
)

# ---------------------------------------------------------------------------------------
# 8. Periods, borders and least rotation
# ---------------------------------------------------------------------------------------
_ho(
    "ho_08_z_algorithm_period",
    "The string-structure report returns wrong borders, confuses the period with the "
    "primitive root and picks a wrong rotation. Repair src/core.py so that evaluate() "
    "satisfies docs/spec.md.",
    spec=r"""
# Periods, borders and the least rotation of a string

`evaluate(s)` (in `src/api.py`) analyses a string `s` of length `n` (arbitrary
characters, compared by code point).

## Output
A dict with exactly these keys:

- `"borders"`: ascending list of every length `L` with `0 < L < n` such that the prefix
  of length `L` equals the suffix of length `L` (`s[:L] == s[n-L:]`).
- `"period"`: the smallest integer `p >= 1` such that `s[i] == s[i+p]` for every `i`
  with `0 <= i < n - p`. (`p = n` always qualifies, so `1 <= period <= n` for a
  non-empty string. The period does not have to divide `n`.)
- `"root"`: the smallest integer `r >= 1` such that `r` divides `n` and `s` equals
  `s[:r]` repeated `n // r` times. This can be larger than the period: for `"abcab"`
  the period is 3 but the root is 5.
- `"rotation"`: the smallest index `k` (`0 <= k < n`) such that the rotation
  `s[k:] + s[:k]` is lexicographically minimal among all `n` rotations.

For the empty string return `{"borders": [], "period": 0, "root": 0, "rotation": 0}`.

Example: `evaluate("abab") == {"borders": [2], "period": 2, "root": 2, "rotation": 0}`.

## Limits
`n <= 2 * 10**5`; everything must run in `O(n)` time (comparing all rotations or all
prefix/suffix pairs directly is too slow).
""",
    core=r"""
def prefix_function(s):
    pi = [0] * len(s)
    k = 0
    for i in range(1, len(s)):
        while k and s[i] != s[k]:
            k = pi[k - 1]
        if s[i] == s[k]:
            k += 1
        pi[i] = k
    return pi


def least_rotation(s):
    n = len(s)
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a = s[(i + k) % n]
        b = s[(j + k) % n]
        if a == b:
            k += 1
            continue
        if a > b:
            i += k + 1
        else:
            j += k + 1
        if i == j:
            j += 1
        k = 0
    return min(i, j)


def analyse(s):
    n = len(s)
    if n == 0:
        return {"borders": [], "period": 0, "root": 0, "rotation": 0}
    pi = prefix_function(s)
    borders = []
    k = pi[-1]
    while k:
        borders.append(k)
        k = pi[k - 1]
    borders.reverse()
    period = n - pi[-1]
    root = period if n % period == 0 else n
    return {"borders": borders, "period": period, "root": root, "rotation": least_rotation(s)}
""",
    bugs=(
        ("        while k and s[i] != s[k]:\n            k = pi[k - 1]\n",
         "        if k and s[i] != s[k]:\n            k = 0\n"),
        ("    root = period if n % period == 0 else n\n", "    root = period\n"),
        ("        if i == j:\n            j += 1\n", ""),
    ),
    api=r"""
from core import analyse


def evaluate(s):
    return analyse(s)
""",
    public=r"""
from api import evaluate


def test_periodic_string():
    assert evaluate("abab") == {"borders": [2], "period": 2, "root": 2, "rotation": 0}


def test_period_is_not_always_the_root():
    out = evaluate("abcab")
    assert (out["borders"], out["period"], out["root"]) == ([2], 3, 5)


def test_border_behind_a_partial_match():
    out = evaluate("aabaaab")
    assert out["borders"] == [3] and out["period"] == 4
    assert evaluate("cba")["rotation"] == 2
""",
    hidden=r"""
import random

from api import evaluate


def _brute(s):
    n = len(s)
    if n == 0:
        return {"borders": [], "period": 0, "root": 0, "rotation": 0}
    borders = [L for L in range(1, n) if s[:L] == s[n - L:]]
    period = next(p for p in range(1, n + 1) if all(s[i] == s[i + p] for i in range(n - p)))
    root = next(r for r in range(1, n + 1) if n % r == 0 and s[:r] * (n // r) == s)
    rotation = min(range(n), key=lambda k: (s[k:] + s[:k], k))
    return {"borders": borders, "period": period, "root": root, "rotation": rotation}


def test_edges():
    assert evaluate("") == {"borders": [], "period": 0, "root": 0, "rotation": 0}
    assert evaluate("x") == {"borders": [], "period": 1, "root": 1, "rotation": 0}
    assert evaluate("aaaa") == {"borders": [1, 2, 3], "period": 1, "root": 1, "rotation": 0}
    assert evaluate("abcab") == {"borders": [2], "period": 3, "root": 5, "rotation": 3}
    assert evaluate("abaababaab") == {"borders": [2, 5], "period": 5, "root": 5, "rotation": 2}
    assert evaluate("abacaba") == {"borders": [1, 3], "period": 4, "root": 7, "rotation": 6}
    assert evaluate("bcabca") == {"borders": [3], "period": 3, "root": 3, "rotation": 2}
    assert evaluate("zyx")["rotation"] == 2
    assert evaluate("baba")["rotation"] == 1
    assert evaluate("B\u00e9aB\u00e9") == {"borders": [2], "period": 3, "root": 5, "rotation": 3}
    for word in ("abcab", "aabaaab", "cba", "zzzy"):
        out = evaluate(word)
        assert list(out) and set(out) == {"borders", "period", "root", "rotation"}


def test_invariants():
    rng = random.Random(8801)
    for _ in range(1500):
        alphabet = rng.choice(("ab", "ab", "abc"))
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        if rng.random() < 0.35:
            s = s[:rng.randint(1, 4)] * rng.randint(1, 5) + s[:rng.randint(0, 3)]
        assert evaluate(s) == _brute(s), s


def test_stress():
    half = 40000
    out = evaluate("ab" * half)
    assert out["period"] == 2 and out["root"] == 2 and out["rotation"] == 0
    assert out["borders"] == list(range(2, 2 * half, 2))
    out = evaluate("b" * half + "a" + "b" * half)
    assert out == {"borders": list(range(1, half + 1)), "period": half + 1,
                   "root": 2 * half + 1, "rotation": half}
    rng = random.Random(8802)
    unit = "".join(rng.choice("abc") for _ in range(1500))
    s = unit * 2 + unit[:700]
    assert evaluate(s) == _brute(s)
""",
)

# ---------------------------------------------------------------------------------------
# 9. Exact expression evaluator
# ---------------------------------------------------------------------------------------
_ho(
    "ho_09_shunting_yard_ast",
    "The formula engine gets power/negation precedence wrong, evaluates both branches of "
    "conditionals and loses exactness on decimals. Repair src/core.py so that evaluate() "
    "satisfies docs/spec.md.",
    spec=r"""
# Exact expression evaluator

`evaluate(expr, env=None)` (in `src/api.py`) parses the string `expr` and returns its
value as a `fractions.Fraction` (always a `Fraction`, also for whole numbers).
`env` maps variable names to `int` or `Fraction` values (`None` means no variables).

## Tokens
- numbers: one or more ASCII digits, optionally followed by `.` and one or more digits
  (`12`, `0.125`). Decimals are exact: `0.1` is `Fraction(1, 10)`. Forms such as `1.`,
  `.5` and `1e3` are syntax errors.
- names: `[A-Za-z_][A-Za-z0-9_]*`
- operators and punctuation: `+ - * / ^ ( ) ? :`
- spaces and tabs may appear between tokens and are ignored; every other character is a
  syntax error. Two adjacent operands (`1 2`, `2x`, `a b`) are a syntax error.

## Grammar (lowest precedence first)
```
expr    := ternary
ternary := sum [ '?' ternary ':' ternary ]
sum     := product { ('+' | '-') product }
product := unary { ('*' | '/') unary }
unary   := ('+' | '-') unary | power
power   := atom [ '^' unary ]
atom    := NUMBER | NAME | '(' expr ')'
```
Consequences: `+ - * /` are left-associative; `^` is right-associative and binds tighter
than a unary sign on its left, while its exponent may carry signs:
`2 ^ 3 ^ 2 == 512`, `-2 ^ 2 == -4`, `(-2) ^ 2 == 4`, `2 ^ -1 == 1/2`,
`2 ^ -1 ^ 2 == 1/2`. The conditional is right-associative and has the lowest
precedence: `a ? b : c ? d : e` is `a ? b : (c ? d : e)` and `1 + 1 ? 2 : 3 + 4` is
`(1 + 1) ? 2 : (3 + 4)`.

The whole string must be consumed by `expr`.

## Semantics
- Arithmetic is exact rational arithmetic.
- `c ? a : b`: evaluate `c`; when it is non-zero the result is `a`, otherwise `b`.
  Only the selected branch is evaluated: evaluation errors inside the other branch
  (division by zero, unknown variable, bad exponent) must not be raised.
- Binary operators evaluate the left operand, then the right operand, then apply the
  operation; the first evaluation error wins.
- `a / b` with `b == 0` raises `ZeroDivisionError`.
- `a ^ b`, checked in this order: `b` must be an integer value (denominator 1),
  otherwise `ValueError`; `abs(b) > 10000` raises `ValueError`; `a == 0` with `b < 0`
  raises `ZeroDivisionError`; `0 ^ 0 == 1`.
- A name that is evaluated but missing from `env` raises `KeyError`.

## Errors
Every syntax error raises `ValueError` (empty or blank input, unbalanced parentheses,
missing operands, `?` without `:`, leftover tokens, illegal characters). Syntax is
checked for the whole expression before anything is evaluated, so a syntax error wins
even when it sits in a branch that would not be selected.

## Limits
At most 500 tokens and at most 40 levels of nested parentheses.
""",
    core=r"""
import re
from fractions import Fraction

_TOKEN = re.compile(r"[ \t]*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|([-+*/^()?:]))")
MAX_EXPONENT = 10000


def tokenize(text):
    text = text.rstrip(" \t")
    tokens = []
    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None:
            raise ValueError(f"unexpected character at offset {pos}")
        if match.group(1) is not None:
            tokens.append(("num", match.group(1)))
        elif match.group(2) is not None:
            tokens.append(("name", match.group(2)))
        else:
            tokens.append(("op", match.group(3)))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        # the operator at the cursor, or None for operands and end of input
        if self.pos < len(self.tokens) and self.tokens[self.pos][0] == "op":
            return self.tokens[self.pos][1]
        return None

    def take(self):
        if self.pos >= len(self.tokens):
            raise ValueError("unexpected end of expression")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def expect(self, op):
        if self.peek() != op:
            raise ValueError(f"expected {op!r}")
        self.pos += 1

    def ternary(self):
        condition = self.sum()
        if self.peek() == "?":
            self.pos += 1
            when_true = self.ternary()
            self.expect(":")
            when_false = self.ternary()
            return ("if", condition, when_true, when_false)
        return condition

    def sum(self):
        node = self.product()
        while self.peek() in ("+", "-"):
            op = self.take()[1]
            node = (op, node, self.product())
        return node

    def product(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()[1]
            node = (op, node, self.unary())
        return node

    def unary(self):
        if self.peek() in ("+", "-"):
            op = self.take()[1]
            operand = self.unary()
            return ("neg", operand) if op == "-" else operand
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == "^":
            self.pos += 1
            return ("^", base, self.unary())
        return base

    def atom(self):
        kind, text = self.take()
        if kind == "num":
            return ("num", Fraction(text))
        if kind == "name":
            return ("var", text)
        if text == "(":
            node = self.ternary()
            self.expect(")")
            return node
        raise ValueError(f"unexpected {text!r}")


def parse(text):
    parser = _Parser(tokenize(text))
    tree = parser.ternary()
    if parser.pos != len(parser.tokens):
        raise ValueError("unexpected trailing input")
    return tree


def _power(base, exponent):
    if exponent.denominator != 1:
        raise ValueError("exponent must be an integer")
    exponent = exponent.numerator
    if abs(exponent) > MAX_EXPONENT:
        raise ValueError("exponent too large")
    if exponent < 0:
        if base == 0:
            raise ZeroDivisionError("zero raised to a negative power")
        return Fraction(1) / base ** -exponent
    return Fraction(base ** exponent)


def _eval(node, env):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        if node[1] not in env:
            raise KeyError(node[1])
        return Fraction(env[node[1]])
    if kind == "neg":
        return -_eval(node[1], env)
    if kind == "if":
        if _eval(node[1], env) != 0:
            return _eval(node[2], env)
        return _eval(node[3], env)
    left = _eval(node[1], env)
    right = _eval(node[2], env)
    if kind == "+":
        return left + right
    if kind == "-":
        return left - right
    if kind == "*":
        return left * right
    if kind == "/":
        if right == 0:
            raise ZeroDivisionError("division by zero")
        return left / right
    return _power(left, right)


def compute(text, env=None):
    tree = parse(text)
    return _eval(tree, {} if env is None else env)
""",
    bugs=(
        ("        if self.peek() == \"^\":\n"
         "            self.pos += 1\n"
         "            return (\"^\", base, self.unary())\n"
         "        return base\n",
         "        while self.peek() == \"^\":\n"
         "            self.pos += 1\n"
         "            base = (\"^\", base, self.atom())\n"
         "        return base\n"),
        ("        if _eval(node[1], env) != 0:\n"
         "            return _eval(node[2], env)\n"
         "        return _eval(node[3], env)\n",
         "        chosen = _eval(node[1], env) != 0\n"
         "        when_true = _eval(node[2], env)\n"
         "        when_false = _eval(node[3], env)\n"
         "        return when_true if chosen else when_false\n"),
        ("            return (\"num\", Fraction(text))\n",
         "            return (\"num\", Fraction(float(text)))\n"),
        ("    if parser.pos != len(parser.tokens):\n"
         "        raise ValueError(\"unexpected trailing input\")\n", ""),
    ),
    api=r"""
from core import compute


def evaluate(expr, env=None):
    return compute(expr, env)
""",
    public=r"""
from fractions import Fraction

from api import evaluate


def test_precedence_and_associativity():
    assert evaluate("1 + 2 * 3 - 4 / 8") == Fraction(13, 2)
    assert evaluate("2 ^ 3 ^ 2") == 512
    assert evaluate("-2 ^ 2") == -4


def test_variables_and_exact_decimals():
    assert evaluate("x * 0.1 + y", {"x": 3, "y": Fraction(1, 5)}) == Fraction(1, 2)


def test_conditional_only_evaluates_the_selected_branch():
    assert evaluate("x ? 10 : 20", {"x": 0}) == 20
    assert evaluate("x ? 1 / x : 7", {"x": 0}) == 7
""",
    hidden=r"""
import random
from fractions import Fraction

import pytest

from api import evaluate

F = Fraction


def test_edges():
    cases = {
        "7": F(7), "  \t 7\t ": F(7), "0.125": F(1, 8), "1.50 * 2": F(3), "0.1 + 0.2": F(3, 10),
        "10 / 4 / 5": F(1, 2), "2 - 3 - 4": F(-5), "2 * (3 + 4) * 5": F(70),
        "2 ^ 3 ^ 2": F(512), "(2 ^ 3) ^ 2": F(64), "-2 ^ 2": F(-4), "(-2) ^ 2": F(4),
        "2 ^ -1": F(1, 2), "2 ^ -1 ^ 2": F(1, 2), "2 ^ - - 2": F(4), "-2 ^ -2": F(-1, 4),
        "--3": F(3), "+-+3": F(-3), "2 - -3": F(5), "2 * -3 ^ 2": F(-18), "0 ^ 0": F(1),
        "4 ^ (4 / 2)": F(16), "(2 / 3) ^ -2": F(9, 4), "(1 / 2) ^ 3": F(1, 8),
        "0 ? 1 : 0 ? 2 : 3": F(3), "1 ? 0 ? 5 : 6 : 7": F(6), "1 + 1 ? 2 : 3 + 4": F(2),
        "0 ? 1 : 2 + 3": F(5), "(0 ? 1 : 2) + 3": F(5), "1 - 1 ? 8 : 9": F(9),
        "0.5 ? 4 : 5": F(4), "2 * (1 ? 3 : 4)": F(6), "1 ? -2 ^ 2 : 0": F(-4),
        "0 ? 1 / 0 : 7": F(7), "1 ? 5 : missing": F(5), "0 ? 2 ^ 0.5 : 3": F(3),
        "1 ? 1 : 0 ^ -1": F(1), "0 ? (1 ? 1 / 0 : 2) : 4": F(4), "2 ^ 100 / 2 ^ 98": F(4),
    }
    for text, want in cases.items():
        got = evaluate(text)
        assert got == want, text
        assert isinstance(got, Fraction), text
    env = {"a_1": 3, "B": F(1, 3), "_": -2}
    assert evaluate("a_1 * B + _", env) == F(-1)
    assert evaluate("B ^ _", env) == F(9)
    assert evaluate("zero ? boom : a_1", {"zero": 0, "a_1": 4}) == 4
    assert env == {"a_1": 3, "B": F(1, 3), "_": -2}


def test_errors():
    for text in ("", "   ", "1 +", "* 2", "(1", "1)", "()", "1 2", "a b", "2x", "2 ** 3", "1 ? 2",
                 "1 ? 2 :", "1 : 2", "? 1 : 2", "1.", ".5", "1e3", "1.2.3", "3 $ 4", "2 ^", "1 ? 2 : (3 +",
                 "0 ? 1 : 2 3", "1,2", "a = 1", "1 + 2\n"):
        with pytest.raises(ValueError):
            evaluate(text)
    for text in ("1 / 0", "0 ^ -1", "1 / (2 - 2)", "1 / 0 ? 1 : 2", "0 ? 1 : 1 / 0", "(1 / 0) ^ 0.5"):
        with pytest.raises(ZeroDivisionError):
            evaluate(text)
    for text in ("2 ^ 0.5", "2 ^ (1 / 2)", "2 ^ 10001", "1 ^ -10001", "0 ^ 0.5", "0 ^ -20000"):
        with pytest.raises(ValueError):
            evaluate(text)
    for text, env in (("x", None), ("x + 1", {}), ("1 ? y : 2", {"x": 1}), ("y ? 1 : 2", {"x": 1})):
        with pytest.raises(KeyError):
            evaluate(text, env)
    assert evaluate("2 ^ 10000") == F(2) ** 10000


# ---- randomised differential check against a tiny tree evaluator -----------------------

def _gen(rng, depth):
    if depth == 0 or rng.random() < 0.2:
        if rng.random() < 0.25:
            return ("var", rng.choice("xyz"))
        return ("num", rng.choice(("0", "1", "2", "3", "7", "0.5", "1.25", "10")))
    kind = rng.choice(("+", "-", "*", "/", "+", "*", "neg", "pos", "^", "if"))
    if kind in ("neg", "pos"):
        return (kind, _gen(rng, depth - 1))
    if kind == "^":
        exponent = ("num", rng.choice(("0", "1", "2", "3")))
        if rng.random() < 0.3:
            exponent = ("neg", exponent)
        return ("^", _gen(rng, depth - 1), exponent)
    if kind == "if":
        return ("if", _gen(rng, depth - 1), _gen(rng, depth - 1), _gen(rng, depth - 1))
    return (kind, _gen(rng, depth - 1), _gen(rng, depth - 1))


def _show(node, need, rng):
    kind = node[0]
    pad = rng.choice(("", " ", " "))
    if kind in ("num", "var"):
        text, level = node[1], 5
    elif kind in ("+", "-"):
        text, level = _show(node[1], 1, rng) + pad + kind + pad + _show(node[2], 2, rng), 1
    elif kind in ("*", "/"):
        text, level = _show(node[1], 2, rng) + pad + kind + pad + _show(node[2], 3, rng), 2
    elif kind in ("neg", "pos"):
        text, level = ("-" if kind == "neg" else "+") + pad + _show(node[1], 3, rng), 3
    elif kind == "^":
        text, level = _show(node[1], 5, rng) + pad + "^" + pad + _show(node[2], 3, rng), 4
    else:
        text = (_show(node[1], 1, rng) + pad + "?" + pad + _show(node[2], 0, rng)
                + pad + ":" + pad + _show(node[3], 0, rng))
        level = 0
    if level < need or rng.random() < 0.1:
        return "(" + pad + text + pad + ")"
    return text


def _value(node, env):
    kind = node[0]
    if kind == "num":
        return F(node[1])
    if kind == "var":
        return F(env[node[1]])
    if kind == "neg":
        return -_value(node[1], env)
    if kind == "pos":
        return _value(node[1], env)
    if kind == "if":
        return _value(node[2], env) if _value(node[1], env) != 0 else _value(node[3], env)
    a = _value(node[1], env)
    b = _value(node[2], env)
    if kind == "+":
        return a + b
    if kind == "-":
        return a - b
    if kind == "*":
        return a * b
    if kind == "/":
        if b == 0:
            raise ZeroDivisionError
        return a / b
    if b < 0 and a == 0:
        raise ZeroDivisionError
    return a ** int(b)


def test_invariants():
    rng = random.Random(9901)
    outcomes = {"value": 0, "zero": 0, "key": 0}
    for _ in range(1200):
        tree = _gen(rng, rng.randint(1, 4))
        text = _show(tree, 0, rng)
        env = {"x": rng.randint(-2, 2), "y": F(rng.randint(-3, 3), 2)}
        try:
            want = _value(tree, env)
        except ZeroDivisionError:
            outcomes["zero"] += 1
            with pytest.raises(ZeroDivisionError):
                evaluate(text, env)
            continue
        except KeyError:
            outcomes["key"] += 1
            with pytest.raises(KeyError):
                evaluate(text, env)
            continue
        outcomes["value"] += 1
        got = evaluate(text, env)
        assert got == want and isinstance(got, Fraction), (text, env)
    assert min(outcomes.values()) > 20


def test_stress():
    text = " + ".join(f"{i} * x ^ 2 / {i + 1}" for i in range(1, 60))
    want = sum(F(i * 9, i + 1) for i in range(1, 60))
    assert evaluate(text, {"x": 3}) == want
    nested = "(" * 40 + "1" + " + 1)" * 40
    assert evaluate(nested) == 41
    chain = " ? 0 : ".join(["0"] * 80) + " ? 1 / 0 : 42"
    assert evaluate(chain) == 42
    assert evaluate(" - ".join(["1"] * 240)) == -238
""",
)

# ---------------------------------------------------------------------------------------
# 10. Project scheduling: smallest topological order and critical path
# ---------------------------------------------------------------------------------------
_ho(
    "ho_10_toposort_lex_kahn",
    "The project planner emits a non-canonical task order and wrong slack values. Repair "
    "src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Project schedule (topological order + critical path)

`evaluate(tasks)` (in `src/api.py`) plans a project.

## Input
`tasks` is a dict mapping a task name (`str`) to a pair `(duration, deps)`:
`duration` is an `int >= 0` and `deps` is a list or tuple of names of tasks that must be
finished before this task may start. A name may be repeated inside `deps`; repeats have
no extra meaning. The input must not be mutated.

## Output
A dict with exactly these keys:

- `"order"`: the lexicographically smallest topological order, as a list of all task
  names. It is built by repeatedly emitting the smallest name (plain Python string
  comparison) among the tasks that have not been emitted yet and whose dependencies
  have all been emitted.
- `"earliest"`: dict name -> earliest start time: `0` for a task without dependencies,
  otherwise the maximum of `earliest[d] + duration[d]` over its dependencies `d`.
- `"makespan"`: the maximum of `earliest[t] + duration[t]` over all tasks (`0` when
  there are no tasks).
- `"latest"`: dict name -> latest start time that does not delay the makespan:
  `makespan - duration[t]` for a task nobody depends on, otherwise
  `min(latest[x] for every task x that depends on t) - duration[t]`.
- `"critical"`: ascending list of the names with `earliest[t] == latest[t]`.

Example:
`evaluate({"b": (2, []), "c": (4, []), "a": (3, ["b"]), "d": (1, ["a", "c"])})` returns
`{"order": ["b", "a", "c", "d"], "earliest": {"a": 2, "b": 0, "c": 0, "d": 5},
"makespan": 6, "latest": {"a": 2, "b": 0, "c": 1, "d": 5}, "critical": ["a", "b", "d"]}`.

## Errors
Raise `ValueError` when a duration is negative, when a dependency names a task that is
not a key of `tasks`, or when the dependencies contain a cycle (a task that depends on
itself is a cycle).

## Limits
Up to `10**5` tasks and dependency links; long dependency chains must not hit the
recursion limit, and the order must be produced in `O((V + E) log V)`.
""",
    core=r"""
import heapq


def schedule(tasks):
    names = sorted(tasks)
    duration = {}
    deps = {}
    for name in names:
        length, requires = tasks[name]
        if length < 0:
            raise ValueError(f"negative duration for {name!r}")
        duration[name] = length
        deps[name] = sorted(set(requires))
    dependents = {name: [] for name in names}
    waiting = {}
    for name in names:
        for dep in deps[name]:
            if dep not in duration:
                raise ValueError(f"unknown dependency {dep!r}")
            dependents[dep].append(name)
        waiting[name] = len(deps[name])

    ready = [name for name in names if waiting[name] == 0]
    heapq.heapify(ready)
    order = []
    earliest = {}
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        earliest[name] = max((earliest[d] + duration[d] for d in deps[name]), default=0)
        for follower in dependents[name]:
            waiting[follower] -= 1
            if waiting[follower] == 0:
                heapq.heappush(ready, follower)
    if len(order) != len(names):
        raise ValueError("dependency cycle")

    makespan = max((earliest[name] + duration[name] for name in names), default=0)
    latest = {}
    for name in reversed(order):
        latest[name] = min((latest[x] for x in dependents[name]), default=makespan) - duration[name]
    critical = [name for name in names if earliest[name] == latest[name]]
    return {
        "order": order,
        "earliest": earliest,
        "makespan": makespan,
        "latest": latest,
        "critical": critical,
    }
""",
    bugs=(
        ("        name = heapq.heappop(ready)\n", "        name = ready.pop(0)\n"),
        ("                heapq.heappush(ready, follower)\n", "                ready.append(follower)\n"),
        ("        latest[name] = min((latest[x] for x in dependents[name]), default=makespan) - duration[name]\n",
         "        latest[name] = min((latest[x] - duration[x] for x in dependents[name]),\n"
         "                           default=makespan - duration[name])\n"),
        ("        deps[name] = sorted(set(requires))\n", "        deps[name] = list(requires)\n"),
        ("            if dep not in duration:\n"
         "                raise ValueError(f\"unknown dependency {dep!r}\")\n"
         "            dependents[dep].append(name)\n",
         "            if name not in dependents[dep]:\n"
         "                dependents[dep].append(name)\n"),
    ),
    api=r"""
from core import schedule


def evaluate(tasks):
    return schedule(tasks)
""",
    public=r"""
from api import evaluate


def test_documented_example():
    out = evaluate({"b": (2, []), "c": (4, []), "a": (3, ["b"]), "d": (1, ["a", "c"])})
    assert out == {
        "order": ["b", "a", "c", "d"],
        "earliest": {"a": 2, "b": 0, "c": 0, "d": 5},
        "makespan": 6,
        "latest": {"a": 2, "b": 0, "c": 1, "d": 5},
        "critical": ["a", "b", "d"],
    }


def test_single_task():
    assert evaluate({"only": (5, [])}) == {
        "order": ["only"], "earliest": {"only": 0}, "makespan": 5,
        "latest": {"only": 0}, "critical": ["only"]}
""",
    hidden=r"""
import random
from itertools import permutations

import pytest

from api import evaluate


def _brute(tasks):
    names = sorted(tasks)
    dur = {n: tasks[n][0] for n in names}
    deps = {n: set(tasks[n][1]) for n in names}
    order = None
    for perm in permutations(names):
        seen = set()
        for name in perm:
            if not deps[name] <= seen:
                break
            seen.add(name)
        else:
            order = list(perm)
            break
    if order is None:
        return None

    def start(n):
        return max((start(d) + dur[d] for d in deps[n]), default=0)

    def tail(n):
        return dur[n] + max((tail(x) for x in names if n in deps[x]), default=0)

    earliest = {n: start(n) for n in names}
    makespan = max((earliest[n] + dur[n] for n in names), default=0)
    latest = {n: makespan - tail(n) for n in names}
    return {"order": order, "earliest": earliest, "makespan": makespan, "latest": latest,
            "critical": [n for n in names if earliest[n] == latest[n]]}


def test_edges():
    assert evaluate({}) == {"order": [], "earliest": {}, "makespan": 0, "latest": {}, "critical": []}
    out = evaluate({"x": (0, []), "y": (0, ("x", "x", "x")), "w": (0, [])})
    assert out == {"order": ["w", "x", "y"], "earliest": {"w": 0, "x": 0, "y": 0}, "makespan": 0,
                   "latest": {"w": 0, "x": 0, "y": 0}, "critical": ["w", "x", "y"]}
    out = evaluate({"B": (1, []), "a": (1, ["B"]), "A": (9, ["a"]), "b": (2, ["B", "B"])})
    assert out["order"] == ["B", "a", "A", "b"]
    assert out["latest"] == {"A": 2, "B": 0, "a": 1, "b": 9} and out["critical"] == ["A", "B", "a"]
    tasks = {"t10": (1, ["t9"]), "t9": (1, []), "t2": (1, ["t10"])}
    snapshot = {k: (v[0], list(v[1])) for k, v in tasks.items()}
    assert evaluate(tasks)["order"] == ["t9", "t10", "t2"]
    assert {k: (v[0], list(v[1])) for k, v in tasks.items()} == snapshot
    # two parallel chains of different length
    out = evaluate({"p1": (3, []), "p2": (3, ["p1"]), "q1": (1, []), "q2": (1, ["q1"]),
                    "end": (0, ["p2", "q2"])})
    assert out["makespan"] == 6 and out["latest"] == {"end": 6, "p1": 0, "p2": 3, "q1": 4, "q2": 5}
    assert out["critical"] == ["end", "p1", "p2"]


def test_errors():
    for bad in ({"a": (1, ["a"])}, {"a": (1, ["b"]), "b": (1, ["a"])}, {"a": (1, ["zz"])},
                {"a": (-1, [])}, {"a": (1, []), "b": (1, ["c"]), "c": (1, ["d"]), "d": (1, ["b"])},
                {"a": (1, ["b", "missing"]), "b": (2, [])}):
        with pytest.raises(ValueError):
            evaluate(bad)


def test_invariants():
    rng = random.Random(10101)
    cyclic = 0
    for _ in range(250):
        n = rng.randint(1, 6)
        names = rng.sample(["a", "b", "c", "d", "e", "f", "g", "A", "Z", "aa", "b1"], n)
        tasks = {}
        for i, name in enumerate(names):
            pool = names[:i] if rng.random() < 0.9 else names
            deps = [rng.choice(pool) for _ in range(rng.randint(0, 3))] if pool else []
            tasks[name] = (rng.randint(0, 5), deps)
        want = _brute(tasks)
        if want is None:
            cyclic += 1
            with pytest.raises(ValueError):
                evaluate(tasks)
        else:
            assert evaluate(tasks) == want, tasks
    assert cyclic > 3


def test_stress():
    n = 20000
    tasks = {f"t{i:05d}": (i % 3, [f"t{i + 1:05d}"] if i + 1 < n else []) for i in range(n)}
    out = evaluate(tasks)
    assert out["order"] == [f"t{i:05d}" for i in range(n - 1, -1, -1)]
    assert out["makespan"] == sum(i % 3 for i in range(n))
    assert out["earliest"] == out["latest"] and len(out["critical"]) == n
    rng = random.Random(10102)
    wide = {f"w{i:04d}": (rng.randint(1, 9), [f"w{j:04d}" for j in rng.sample(range(i), min(i, 3))])
            for i in range(3000)}
    out = evaluate(wide)
    position = {name: k for k, name in enumerate(out["order"])}
    assert all(position[d] < position[name] for name, (_, deps) in wide.items() for d in deps)
    assert all(out["earliest"][t] <= out["latest"][t] for t in wide)
    assert min(out["latest"].values()) == 0 and out["order"][0] == "w0000"
""",
)

# ---------------------------------------------------------------------------------------
# 11. Sequence engine on an implicit treap
# ---------------------------------------------------------------------------------------
_ho(
    "ho_11_treap_implicit_rope",
    "The sequence engine returns wrong sums and minima after range updates and repeated "
    "reversals. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Editable integer sequence

`evaluate(initial, ops)` (in `src/api.py`) starts from the list of integers `initial`
(possibly empty; it must not be mutated) and applies the operations in `ops` in order.
Positions are 0-based and refer to the sequence as it is at that moment; `n` denotes its
current length.

## Operations (tuples)
| operation | meaning | valid when |
|---|---|---|
| `("insert", i, x)` | insert `x` so that it ends up at position `i` | `0 <= i <= n` |
| `("delete", i)` | remove the element at position `i` | `0 <= i < n` |
| `("reverse", l, r)` | reverse the order of the elements at positions `l..r` (inclusive) | `0 <= l <= r < n` |
| `("add", l, r, d)` | add the integer `d` to every element at positions `l..r` | `0 <= l <= r < n` |
| `("sum", l, r)` | query: sum of the elements at positions `l..r` | `0 <= l <= r < n` |
| `("min", l, r)` | query: minimum of the elements at positions `l..r` | `0 <= l <= r < n` |

## Output
A tuple `(results, final)`: `results` is the list of the answers of the `sum` / `min`
queries in the order they were asked, and `final` is the sequence after all operations,
as a list.

Example: `evaluate([5, 1, 4], [("add", 0, 1, 10), ("reverse", 0, 2), ("sum", 0, 1),
("min", 1, 2)])` returns `([15, 11], [4, 11, 15])`.

## Errors
Raise `ValueError` for an unknown operation name, a wrong number of fields, or an index
outside the valid range given in the table (this includes every range operation on an
empty sequence and `l > r`).

## Limits
Up to `2 * 10**4` initial elements and operations; each operation must take
`O(log n)` expected time. Values stay exact Python integers (they may be negative and
may grow large).
""",
    core=r"""
import random


class _Node:
    __slots__ = ("value", "priority", "left", "right", "size", "total", "low", "add", "flip")

    def __init__(self, value, priority):
        self.value = value
        self.priority = priority
        self.left = None
        self.right = None
        self.size = 1
        self.total = value
        self.low = value
        self.add = 0        # pending increment for both subtrees
        self.flip = False   # pending reversal of this subtree


def _apply_add(node, delta):
    node.value += delta
    node.total += delta * node.size
    node.low += delta
    node.add += delta


def _push(node):
    if node.flip:
        node.left, node.right = node.right, node.left
        if node.left is not None:
            node.left.flip = not node.left.flip
        if node.right is not None:
            node.right.flip = not node.right.flip
        node.flip = False
    if node.add:
        if node.left is not None:
            _apply_add(node.left, node.add)
        if node.right is not None:
            _apply_add(node.right, node.add)
        node.add = 0


def _pull(node):
    size = 1
    total = node.value
    low = node.value
    for child in (node.left, node.right):
        if child is not None:
            size += child.size
            total += child.total
            if child.low < low:
                low = child.low
    node.size = size
    node.total = total
    node.low = low


def _split(node, count):
    # returns (first `count` elements, the rest)
    if node is None:
        return None, None
    _push(node)
    left_size = node.left.size if node.left is not None else 0
    if count <= left_size:
        first, rest = _split(node.left, count)
        node.left = rest
        _pull(node)
        return first, node
    first, rest = _split(node.right, count - left_size - 1)
    node.right = first
    _pull(node)
    return node, rest


def _merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a.priority > b.priority:
        _push(a)
        a.right = _merge(a.right, b)
        _pull(a)
        return a
    _push(b)
    b.left = _merge(a, b.left)
    _pull(b)
    return b


class Sequence:
    def __init__(self, values, seed=20240917):
        self._rng = random.Random(seed)
        self.root = None
        for value in values:
            self.root = _merge(self.root, _Node(value, self._rng.random()))

    def __len__(self):
        return self.root.size if self.root is not None else 0

    def _cut(self, l, r):
        if not 0 <= l <= r < len(self):
            raise ValueError("range out of bounds")
        left, rest = _split(self.root, l)
        middle, right = _split(rest, r - l + 1)
        return left, middle, right

    def _join(self, left, middle, right):
        self.root = _merge(_merge(left, middle), right)

    def insert(self, index, value):
        if not 0 <= index <= len(self):
            raise ValueError("insert position out of bounds")
        left, right = _split(self.root, index)
        self._join(left, _Node(value, self._rng.random()), right)

    def delete(self, index):
        left, _, right = self._cut(index, index)
        self._join(left, None, right)

    def reverse(self, l, r):
        left, middle, right = self._cut(l, r)
        middle.flip = not middle.flip
        self._join(left, middle, right)

    def add(self, l, r, delta):
        left, middle, right = self._cut(l, r)
        _apply_add(middle, delta)
        self._join(left, middle, right)

    def total(self, l, r):
        left, middle, right = self._cut(l, r)
        answer = middle.total
        self._join(left, middle, right)
        return answer

    def lowest(self, l, r):
        left, middle, right = self._cut(l, r)
        answer = middle.low
        self._join(left, middle, right)
        return answer

    def to_list(self):
        out = []
        stack = []
        node = self.root
        while stack or node is not None:
            while node is not None:
                _push(node)
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append(node.value)
            node = node.right
        return out


_ARITY = {"insert": 3, "delete": 2, "reverse": 3, "add": 4, "sum": 3, "min": 3}


def run(initial, ops):
    seq = Sequence(initial)
    results = []
    for op in ops:
        if not op or op[0] not in _ARITY or len(op) != _ARITY[op[0]]:
            raise ValueError(f"malformed operation: {op!r}")
        name = op[0]
        if name == "insert":
            seq.insert(op[1], op[2])
        elif name == "delete":
            seq.delete(op[1])
        elif name == "reverse":
            seq.reverse(op[1], op[2])
        elif name == "add":
            seq.add(op[1], op[2], op[3])
        elif name == "sum":
            results.append(seq.total(op[1], op[2]))
        else:
            results.append(seq.lowest(op[1], op[2]))
    return results, seq.to_list()
""",
    bugs=(
        ("    node.total += delta * node.size\n", "    node.total += delta\n"),
        ("    _push(b)\n    b.left = _merge(a, b.left)\n", "    b.left = _merge(a, b.left)\n"),
        ("            node.left.flip = not node.left.flip\n", "            node.left.flip = True\n"),
        ("        if not 0 <= index <= len(self):\n", "        if not 0 <= index < len(self):\n"),
    ),
    api=r"""
from core import run


def evaluate(initial, ops):
    return run(initial, ops)
""",
    public=r"""
from api import evaluate


def test_range_add_then_reverse():
    ops = [("add", 0, 7, 10), ("sum", 0, 7), ("reverse", 2, 5), ("min", 2, 4), ("sum", 0, 3)]
    assert evaluate([5, 1, 4, 2, 8, 6, 3, 7], ops) == (
        [116, 12, 60], [15, 11, 16, 18, 12, 14, 13, 17])


def test_insert_and_delete():
    ops = [("insert", 0, 7), ("insert", 2, 9), ("delete", 1), ("sum", 0, 2), ("min", 0, 2)]
    assert evaluate([1, 2], ops) == ([18, 2], [7, 9, 2])
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _model(initial, ops):
    seq = list(initial)
    results = []
    for op in ops:
        name = op[0]
        if name == "insert":
            seq.insert(op[1], op[2])
        elif name == "delete":
            del seq[op[1]]
        elif name == "reverse":
            seq[op[1]:op[2] + 1] = seq[op[1]:op[2] + 1][::-1]
        elif name == "add":
            for i in range(op[1], op[2] + 1):
                seq[i] += op[3]
        elif name == "sum":
            results.append(sum(seq[op[1]:op[2] + 1]))
        else:
            results.append(min(seq[op[1]:op[2] + 1]))
    return results, seq


def _random_ops(rng, size, count, weights):
    ops = []
    for _ in range(count):
        name = rng.choices(("insert", "delete", "reverse", "add", "sum", "min"), weights)[0]
        if name == "insert":
            ops.append((name, rng.randint(0, size), rng.randint(-50, 50)))
            size += 1
            continue
        if size == 0:
            continue
        if name == "delete":
            ops.append((name, rng.randrange(size)))
            size -= 1
            continue
        l = rng.randrange(size)
        r = rng.randint(l, size - 1)
        if rng.random() < 0.2:
            l, r = 0, size - 1
        ops.append((name, l, r, rng.randint(-9, 9)) if name == "add" else (name, l, r))
    return ops


def test_edges():
    assert evaluate([], []) == ([], [])
    assert evaluate([], [("insert", 0, 3), ("insert", 1, 4), ("insert", 0, 5)]) == ([], [5, 3, 4])
    assert evaluate([2], [("delete", 0)]) == ([], [])
    ops = [("reverse", 0, 3), ("reverse", 0, 3), ("reverse", 1, 2), ("reverse", 0, 3), ("sum", 0, 0)]
    assert evaluate([1, 2, 3, 4], ops) == ([4], [4, 2, 3, 1])
    ops = [("add", 0, 4, 10**12), ("add", 1, 3, -1), ("reverse", 0, 2), ("min", 0, 4), ("sum", 2, 4)]
    assert evaluate([0, 0, 0, 0, 0], ops) == ([10**12 - 1, 3 * 10**12 - 1], [10**12 - 1, 10**12 - 1, 10**12, 10**12 - 1, 10**12])
    initial = [3, 1, 2]
    assert evaluate(initial, [("reverse", 0, 2), ("min", 0, 1)]) == ([1], [2, 1, 3])
    assert initial == [3, 1, 2]
    for bad in ([("sum", 0, 3)], [("min", -1, 1)], [("reverse", 2, 1)], [("insert", 4, 0)],
                [("insert", -1, 0)], [("delete", 3)], [("add", 0, 3, 1)], [("swap", 0, 1)],
                [("sum", 0)], [("add", 0, 1)], [("delete", 0), ("delete", 0), ("delete", 0), ("min", 0, 0)]):
        with pytest.raises(ValueError):
            evaluate([1, 2, 3], bad)
    with pytest.raises(ValueError):
        evaluate([], [("sum", 0, 0)])


def test_invariants():
    rng = random.Random(11101)
    for round_no in range(250):
        initial = [rng.randint(-20, 20) for _ in range(rng.randint(0, 9))]
        weights = (2, 2, 3, 3, 2, 2) if round_no % 2 else (1, 1, 5, 4, 3, 3)
        ops = _random_ops(rng, len(initial), rng.randint(1, 25), weights)
        assert evaluate(initial, ops) == _model(initial, ops), (initial, ops)


def test_stress():
    rng = random.Random(11102)
    initial = [rng.randint(-1000, 1000) for _ in range(1000)]
    ops = _random_ops(rng, len(initial), 1000, (2, 2, 3, 3, 3, 3))
    assert evaluate(initial, ops) == _model(initial, ops)
""",
)

# ---------------------------------------------------------------------------------------
# 12. Lazy segment tree with assign + add
# ---------------------------------------------------------------------------------------
_ho(
    "ho_12_segment_tree_lazy",
    "Range queries return stale values when assignments and increments overlap. Repair "
    "src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Range assign / range add / range sum / range max

`evaluate(values, ops)` (in `src/api.py`) starts from the list of integers `values`
(length `n`, not mutated) and processes `ops` in order. All ranges are inclusive,
0-based, and must satisfy `0 <= l <= r < n`.

## Operations (tuples)
- `("assign", l, r, x)`: set every element at positions `l..r` to `x`.
- `("add", l, r, d)`: add `d` to every element at positions `l..r`.
- `("sum", l, r)`: query the sum of the elements at positions `l..r`.
- `("max", l, r)`: query the maximum of the elements at positions `l..r`.

Updates take effect in the order given: an `add` issued after an `assign` adds on top of
the assigned value, and an `assign` issued after an `add` discards that earlier
increment for the positions it covers.

## Output
The list of query answers (for `sum` and `max`), in the order the queries appear.

Example: `evaluate([1, 2, 3, 4], [("assign", 0, 3, 5), ("add", 1, 2, 2), ("sum", 0, 3),
("max", 0, 1), ("assign", 2, 3, -1), ("max", 2, 3), ("sum", 1, 2)])` returns
`[24, 7, -1, 6]`.

## Errors
Raise `ValueError` for an unknown operation name, a wrong number of fields, or a range
that violates `0 <= l <= r < n`. With `n == 0` every operation is therefore an error,
while `evaluate([], [])` returns `[]`.

## Limits
`n` and `len(ops)` up to `10**5`; every operation must run in `O(log n)`. Values can
be negative and arbitrarily large; results are exact.
""",
    core=r"""
class LazyTree:
    def __init__(self, values):
        self.n = len(values)
        size = 4 * max(1, self.n)
        self.total = [0] * size
        self.best = [0] * size
        self.assign = [None] * size   # pending "set to x" for the children
        self.add = [0] * size         # pending "add d" for the children
        if self.n:
            self._build(1, 0, self.n - 1, values)

    def _build(self, o, lo, hi, values):
        if lo == hi:
            self.total[o] = self.best[o] = values[lo]
            return
        mid = (lo + hi) // 2
        self._build(2 * o, lo, mid, values)
        self._build(2 * o + 1, mid + 1, hi, values)
        self._pull(o)

    def _pull(self, o):
        self.total[o] = self.total[2 * o] + self.total[2 * o + 1]
        self.best[o] = max(self.best[2 * o], self.best[2 * o + 1])

    def _set(self, o, lo, hi, x):
        self.total[o] = x * (hi - lo + 1)
        self.best[o] = x
        self.assign[o] = x
        self.add[o] = 0

    def _inc(self, o, lo, hi, d):
        self.total[o] += d * (hi - lo + 1)
        self.best[o] += d
        if self.assign[o] is not None:
            self.assign[o] += d
        else:
            self.add[o] += d

    def _push(self, o, lo, hi):
        mid = (lo + hi) // 2
        if self.assign[o] is not None:
            self._set(2 * o, lo, mid, self.assign[o])
            self._set(2 * o + 1, mid + 1, hi, self.assign[o])
            self.assign[o] = None
        if self.add[o]:
            self._inc(2 * o, lo, mid, self.add[o])
            self._inc(2 * o + 1, mid + 1, hi, self.add[o])
            self.add[o] = 0

    def update(self, o, lo, hi, l, r, kind, x):
        if l <= lo and hi <= r:
            if kind == "assign":
                self._set(o, lo, hi, x)
            else:
                self._inc(o, lo, hi, x)
            return
        self._push(o, lo, hi)
        mid = (lo + hi) // 2
        if l <= mid:
            self.update(2 * o, lo, mid, l, r, kind, x)
        if r > mid:
            self.update(2 * o + 1, mid + 1, hi, l, r, kind, x)
        self._pull(o)

    def query(self, o, lo, hi, l, r):
        # returns (sum, max) of the intersection, which is never empty
        if l <= lo and hi <= r:
            return self.total[o], self.best[o]
        self._push(o, lo, hi)
        mid = (lo + hi) // 2
        if r <= mid:
            return self.query(2 * o, lo, mid, l, r)
        if l > mid:
            return self.query(2 * o + 1, mid + 1, hi, l, r)
        left = self.query(2 * o, lo, mid, l, r)
        right = self.query(2 * o + 1, mid + 1, hi, l, r)
        return left[0] + right[0], max(left[1], right[1])


_ARITY = {"assign": 4, "add": 4, "sum": 3, "max": 3}


def run(values, ops):
    tree = LazyTree(values)
    n = tree.n
    answers = []
    for op in ops:
        if not op or op[0] not in _ARITY or len(op) != _ARITY[op[0]]:
            raise ValueError(f"malformed operation: {op!r}")
        name, l, r = op[0], op[1], op[2]
        if not 0 <= l <= r < n:
            raise ValueError("range out of bounds")
        if name in ("assign", "add"):
            tree.update(1, 0, n - 1, l, r, name, op[3])
        else:
            total, best = tree.query(1, 0, n - 1, l, r)
            answers.append(total if name == "sum" else best)
    return answers
""",
    bugs=(
        ("        self.assign[o] = x\n        self.add[o] = 0\n", "        self.assign[o] = x\n"),
        ("        self._push(o, lo, hi)\n        mid = (lo + hi) // 2\n        if l <= mid:\n",
         "        mid = (lo + hi) // 2\n        if l <= mid:\n"),
        ("        if self.assign[o] is not None:\n            self.assign[o] += d\n        else:\n            self.add[o] += d\n",
         "        self.add[o] += d\n"),
        ("        if not 0 <= l <= r < n:\n", "        if not (0 <= l < n and 0 <= r < n):\n"),
    ),
    api=r"""
from core import run


def evaluate(values, ops):
    return run(values, ops)
""",
    public=r"""
from api import evaluate


def test_documented_example():
    ops = [("assign", 0, 3, 5), ("add", 1, 2, 2), ("sum", 0, 3), ("max", 0, 1),
           ("assign", 2, 3, -1), ("max", 2, 3), ("sum", 1, 2)]
    assert evaluate([1, 2, 3, 4], ops) == [24, 7, -1, 6]


def test_queries_without_updates():
    assert evaluate([3, -1, 4, 1, -5], [("sum", 0, 4), ("max", 1, 1), ("max", 3, 4)]) == [2, -1, 1]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _model(values, ops):
    data = list(values)
    answers = []
    for op in ops:
        name, l, r = op[0], op[1], op[2]
        if name == "assign":
            data[l:r + 1] = [op[3]] * (r - l + 1)
        elif name == "add":
            data[l:r + 1] = [v + op[3] for v in data[l:r + 1]]
        elif name == "sum":
            answers.append(sum(data[l:r + 1]))
        else:
            answers.append(max(data[l:r + 1]))
    return answers


def _random_ops(rng, n, count, spread):
    ops = []
    for _ in range(count):
        l = rng.randrange(n)
        r = rng.randint(l, n - 1)
        if rng.random() < 0.15:
            l, r = 0, n - 1
        name = rng.choice(("assign", "add", "add", "sum", "max"))
        ops.append((name, l, r, rng.randint(-spread, spread)) if name in ("assign", "add")
                   else (name, l, r))
    return ops


def test_edges():
    assert evaluate([], []) == []
    assert evaluate([-7], [("max", 0, 0), ("add", 0, 0, -3), ("sum", 0, 0), ("assign", 0, 0, 0),
                           ("max", 0, 0)]) == [-7, -10, 0]
    ops = [("add", 0, 7, 5), ("assign", 2, 5, 1), ("add", 0, 7, -2), ("assign", 4, 4, 100),
           ("sum", 0, 7), ("max", 0, 3), ("max", 5, 7), ("sum", 2, 5), ("max", 4, 4)]
    assert evaluate([0] * 8, ops) == [9 + 100, 3, 3, -3 + 100, 100]
    ops = [("assign", 0, 2, 0), ("add", 0, 2, 0), ("assign", 1, 1, 10**15), ("add", 0, 2, -10**15),
           ("max", 0, 2), ("sum", 0, 2)]
    assert evaluate([4, 5, 6], ops) == [0, -2 * 10**15]
    values = [1, 2, 3]
    assert evaluate(values, [("assign", 0, 2, 9), ("sum", 0, 2)]) == [27] and values == [1, 2, 3]
    for bad in ([("sum", 0, 3)], [("sum", -1, 1)], [("max", 2, 1)], [("add", 1, 0, 5)],
                [("assign", 0, 3, 1)], [("min", 0, 1)], [("sum", 0)], [("add", 0, 1)], [("sum", 0, 1, 2)]):
        with pytest.raises(ValueError):
            evaluate([1, 2, 3], bad)
    with pytest.raises(ValueError):
        evaluate([], [("sum", 0, 0)])


def test_invariants():
    rng = random.Random(12101)
    for _ in range(300):
        n = rng.randint(1, 10)
        values = [rng.randint(-9, 9) for _ in range(n)]
        ops = _random_ops(rng, n, rng.randint(1, 30), 9)
        assert evaluate(values, ops) == _model(values, ops), (values, ops)


def test_stress():
    rng = random.Random(12102)
    n = 1500
    values = [rng.randint(-10**9, 10**9) for _ in range(n)]
    ops = _random_ops(rng, n, 2000, 10**9)
    assert evaluate(values, ops) == _model(values, ops)
""",
)

# ---------------------------------------------------------------------------------------
# 13. Dynamic multiset with order statistics
# ---------------------------------------------------------------------------------------
_ho(
    "ho_13_fenwick_order_stat",
    "The order-statistics multiset miscounts around equal values and returns the wrong "
    "k-th element. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Dynamic multiset with order statistics

`evaluate(ops)` (in `src/api.py`) processes a list of operations on an initially empty
multiset of integers (any magnitude, negative values included) and returns a list with
exactly one result per operation.

## Operations (tuples)
| operation | effect | result appended |
|---|---|---|
| `("add", x)` | insert one copy of `x` | number of copies of `x` now stored |
| `("remove", x)` | delete one copy of `x` if at least one is stored | `True` if a copy was deleted, else `False` (multiset unchanged) |
| `("count_less", x)` | - | number of stored elements strictly smaller than `x` |
| `("count_range", lo, hi)` | - | number of stored elements `v` with `lo <= v <= hi`; `0` when `lo > hi` |
| `("kth", k)` | - | the element at 0-based position `k` of the stored elements in ascending order (equal elements occupy consecutive positions), or `None` when `k < 0` or `k >=` current size |

The arguments of `count_less`, `count_range` and `remove` are arbitrary integers; they
do not have to be values that were ever added.

Example: `evaluate([("add", 5), ("add", 3), ("add", 5), ("count_less", 5),
("count_range", 3, 5), ("kth", 0), ("kth", 2), ("remove", 3), ("kth", 0)])` returns
`[1, 1, 2, 1, 3, 3, 5, True, 5]`.

## Errors
The whole list is validated first: an unknown operation name or a wrong number of
fields raises `ValueError` before any operation is applied.

## Limits
Up to `10**5` operations with values up to `10**18` in magnitude; every operation must
run in `O(log n)`.
""",
    core=r"""
from bisect import bisect_left, bisect_right


class Fenwick:
    def __init__(self, n):
        self.n = n
        self.tree = [0] * (n + 1)

    def add(self, slot, delta):
        i = slot + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def prefix(self, slots):
        # total stored in the first `slots` slots
        total = 0
        while slots > 0:
            total += self.tree[slots]
            slots -= slots & -slots
        return total

    def kth(self, k):
        # slot that holds the element with 0-based rank k (k must be < total)
        pos = 0
        step = 1 << self.n.bit_length()
        while step:
            nxt = pos + step
            if nxt <= self.n and self.tree[nxt] <= k:
                pos = nxt
                k -= self.tree[nxt]
            step >>= 1
        return pos


_ARITY = {"add": 2, "remove": 2, "count_less": 2, "count_range": 3, "kth": 2}


def run(ops):
    for op in ops:
        if not op or op[0] not in _ARITY or len(op) != _ARITY[op[0]]:
            raise ValueError(f"malformed operation: {op!r}")
    coords = sorted({op[1] for op in ops if op[0] == "add"})
    slot_of = {x: i for i, x in enumerate(coords)}
    fenwick = Fenwick(len(coords))
    copies = [0] * len(coords)
    size = 0
    out = []
    for op in ops:
        name = op[0]
        if name == "add":
            slot = slot_of[op[1]]
            copies[slot] += 1
            fenwick.add(slot, 1)
            size += 1
            out.append(copies[slot])
        elif name == "remove":
            slot = slot_of.get(op[1])
            if slot is None or copies[slot] == 0:
                out.append(False)
            else:
                copies[slot] -= 1
                fenwick.add(slot, -1)
                size -= 1
                out.append(True)
        elif name == "count_less":
            out.append(fenwick.prefix(bisect_left(coords, op[1])))
        elif name == "count_range":
            lo, hi = op[1], op[2]
            if lo > hi:
                out.append(0)
            else:
                out.append(fenwick.prefix(bisect_right(coords, hi)) - fenwick.prefix(bisect_left(coords, lo)))
        else:
            k = op[1]
            if not 0 <= k < size:
                out.append(None)
            else:
                out.append(coords[fenwick.kth(k)])
    return out
""",
    bugs=(
        ("            if nxt <= self.n and self.tree[nxt] <= k:\n",
         "            if nxt <= self.n and self.tree[nxt] < k:\n"),
        ("            if slot is None or copies[slot] == 0:\n", "            if slot is None:\n"),
        ("            out.append(fenwick.prefix(bisect_left(coords, op[1])))\n",
         "            out.append(fenwick.prefix(bisect_right(coords, op[1])))\n"),
        ("            if lo > hi:\n                out.append(0)\n            else:\n"
         "                out.append(fenwick.prefix(bisect_right(coords, hi)) - fenwick.prefix(bisect_left(coords, lo)))\n",
         "            out.append(fenwick.prefix(bisect_right(coords, hi)) - fenwick.prefix(bisect_left(coords, lo)))\n"),
    ),
    api=r"""
from core import run


def evaluate(ops):
    return run(ops)
""",
    public=r"""
from api import evaluate


def test_documented_example():
    ops = [("add", 5), ("add", 3), ("add", 5), ("count_less", 5), ("count_range", 3, 5),
           ("kth", 0), ("kth", 2), ("remove", 3), ("kth", 0)]
    assert evaluate(ops) == [1, 1, 2, 1, 3, 3, 5, True, 5]


def test_queries_on_values_never_added():
    ops = [("add", 10), ("add", 20), ("count_less", 15), ("count_range", 11, 19),
           ("count_range", 0, 100), ("remove", 15), ("kth", 2)]
    assert evaluate(ops) == [1, 1, 1, 0, 2, False, None]
""",
    hidden=r"""
import bisect
import random

import pytest

from api import evaluate


def _model(ops):
    data = []
    out = []
    for op in ops:
        name = op[0]
        if name == "add":
            bisect.insort(data, op[1])
            out.append(bisect.bisect_right(data, op[1]) - bisect.bisect_left(data, op[1]))
        elif name == "remove":
            i = bisect.bisect_left(data, op[1])
            if i < len(data) and data[i] == op[1]:
                del data[i]
                out.append(True)
            else:
                out.append(False)
        elif name == "count_less":
            out.append(bisect.bisect_left(data, op[1]))
        elif name == "count_range":
            out.append(max(0, bisect.bisect_right(data, op[2]) - bisect.bisect_left(data, op[1])))
        else:
            out.append(data[op[1]] if 0 <= op[1] < len(data) else None)
    return out


def _random_ops(rng, count, lo, hi):
    ops = []
    for _ in range(count):
        name = rng.choice(("add", "add", "add", "remove", "remove", "count_less", "count_range", "kth"))
        if name == "count_range":
            ops.append((name, rng.randint(lo, hi), rng.randint(lo, hi)))
        elif name == "kth":
            ops.append((name, rng.randint(-1, max(2, count // 3))))
        else:
            ops.append((name, rng.randint(lo, hi)))
    return ops


def test_edges():
    assert evaluate([]) == []
    assert evaluate([("kth", 0), ("remove", 1), ("count_less", 5), ("count_range", -9, 9)]) == [None, False, 0, 0]
    ops = [("add", 7), ("remove", 7), ("remove", 7), ("kth", 0), ("count_range", 7, 7), ("add", 7), ("kth", 0)]
    assert evaluate(ops) == [1, True, False, None, 0, 1, 7]
    ops = [("add", 2), ("add", 2), ("add", 2), ("kth", 0), ("kth", 1), ("kth", 2), ("kth", 3), ("kth", -1),
           ("count_less", 2), ("count_less", 3), ("count_range", 2, 2), ("count_range", 3, 1)]
    assert evaluate(ops) == [1, 2, 3, 2, 2, 2, None, None, 0, 3, 3, 0]
    big = 10**18
    ops = [("add", -big), ("add", big), ("add", 0), ("count_less", big), ("count_range", -big, big),
           ("count_range", -big + 1, big - 1), ("kth", 2), ("kth", 0), ("count_range", 1, -1),
           ("count_range", 5, -5)]
    assert evaluate(ops) == [1, 1, 1, 2, 3, 1, big, -big, 0, 0]
    ops = [("add", 1), ("add", 5), ("add", 9), ("add", 5), ("remove", 5), ("kth", 1), ("kth", 2),
           ("remove", 5), ("kth", 1), ("count_less", 9), ("remove", 5), ("count_less", 9)]
    assert evaluate(ops) == [1, 1, 1, 2, True, 5, 9, True, 9, 1, False, 1]
    for bad in ([("add", 1), ("pop",)], [("add", 1), ("kth",)], [("add", 1, 2)], [("count_range", 1)]):
        with pytest.raises(ValueError):
            evaluate(bad)


def test_invariants():
    rng = random.Random(13101)
    for _ in range(300):
        lo, hi = rng.choice(((0, 4), (-3, 3), (-10**12, 10**12), (0, 30)))
        ops = _random_ops(rng, rng.randint(1, 40), lo, hi)
        assert evaluate(ops) == _model(ops), ops


def test_stress():
    rng = random.Random(13102)
    ops = _random_ops(rng, 6000, -3000, 3000)
    assert evaluate(ops) == _model(ops)
    ops = [("add", i * 7919 % 10007) for i in range(5000)] + [("kth", i) for i in range(0, 5000, 5)]
    out = evaluate(ops)
    assert out[:5000] == [1] * 5000
    assert out[5000:] == sorted(i * 7919 % 10007 for i in range(5000))[::5]
""",
)

# ---------------------------------------------------------------------------------------
# 14. Offline dynamic bipartiteness / connectivity
# ---------------------------------------------------------------------------------------
_ho(
    "ho_14_dsu_rollback_bipartite",
    "The offline dynamic-graph analyser forgets edges that are never removed and keeps "
    "stale state after removals. Repair src/core.py so that evaluate() satisfies "
    "docs/spec.md.",
    spec=r"""
# Dynamic graph: bipartiteness and component count over time

`evaluate(n, events)` (in `src/api.py`) replays a timeline on an undirected graph with
vertices `0 .. n-1` that initially has no edges.

## Events (tuples, processed in order)
- `("add", u, v)`: insert the edge between `u` and `v`.
- `("remove", u, v)`: delete the edge between `u` and `v`.
- `("query",)`: report the current graph.

An edge is identified by its unordered pair: `("add", 1, 2)` and `("remove", 2, 1)` refer
to the same edge. At most one edge per pair exists at a time. A self-loop (`u == v`) is a
legal edge; a graph containing a self-loop is not bipartite.

## Output
One tuple `(is_bipartite, components)` per `query` event, in order:
- `is_bipartite` (`bool`): whether the current graph has no odd cycle (a self-loop
  counts as an odd cycle);
- `components` (`int`): the number of connected components among all `n` vertices
  (isolated vertices count; a self-loop does not connect anything new).

Example: `evaluate(4, [("add", 0, 1), ("add", 1, 2), ("query",), ("add", 2, 0), ("query",),
("remove", 1, 2), ("query",)])` returns `[(True, 2), (False, 2), (True, 2)]`.

## Errors
Raise `ValueError` when an endpoint is not in `0 .. n-1`, when an `add` names an edge
that is currently present, when a `remove` names an edge that is not currently present,
or when the event name is unknown. Validation covers the whole timeline (also events
after the last query).

## Limits
Up to `10**5` vertices and `10**5` events. Recomputing the graph from scratch at every
query is too slow; the intended solution is offline (edge lifetimes over the query
timeline with an undoable union-find).
""",
    core=r"""
class RollbackDSU:
    # union-find with parity (2-colouring) and undo; no path compression on purpose
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.parity = [0] * n      # colour relative to the parent
        self.components = n
        self.conflicts = 0         # number of currently active odd-cycle edges
        self.log = []

    def find(self, x):
        colour = 0
        while self.parent[x] != x:
            colour ^= self.parity[x]
            x = self.parent[x]
        return x, colour

    def union(self, u, v):
        root_u, colour_u = self.find(u)
        root_v, colour_v = self.find(v)
        if root_u == root_v:
            if colour_u == colour_v:
                self.conflicts += 1
                self.log.append(None)
            return
        if self.rank[root_u] < self.rank[root_v]:
            root_u, root_v = root_v, root_u
        bumped = self.rank[root_u] == self.rank[root_v]
        self.parent[root_v] = root_u
        self.parity[root_v] = colour_u ^ colour_v ^ 1
        if bumped:
            self.rank[root_u] += 1
        self.components -= 1
        self.log.append((root_v, root_u, bumped))

    def rollback(self, size):
        while len(self.log) > size:
            entry = self.log.pop()
            if entry is None:
                self.conflicts -= 1
                continue
            child, root, bumped = entry
            self.parent[child] = child
            self.parity[child] = 0
            if bumped:
                self.rank[root] -= 1
            self.components += 1


def _lifetimes(n, events):
    # returns (number of queries, [(first query, last query, edge)])
    queries = 0
    opened = {}
    spans = []
    for event in events:
        kind = event[0]
        if kind == "query":
            queries += 1
            continue
        if kind not in ("add", "remove"):
            raise ValueError(f"unknown event: {kind!r}")
        _, u, v = event
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("endpoint out of range")
        edge = (u, v) if u <= v else (v, u)
        if kind == "add":
            if edge in opened:
                raise ValueError("edge already present")
            opened[edge] = queries
        else:
            if edge not in opened:
                raise ValueError("edge not present")
            start = opened.pop(edge)
            if start < queries:
                spans.append((start, queries - 1, edge))
    for edge, start in opened.items():
        if start < queries:
            spans.append((start, queries - 1, edge))
    return queries, spans


def solve(n, events):
    queries, spans = _lifetimes(n, events)
    if queries == 0:
        return []
    buckets = [[] for _ in range(4 * queries)]

    def cover(o, lo, hi, l, r, edge):
        if l <= lo and hi <= r:
            buckets[o].append(edge)
            return
        mid = (lo + hi) // 2
        if l <= mid:
            cover(2 * o, lo, mid, l, r, edge)
        if r > mid:
            cover(2 * o + 1, mid + 1, hi, l, r, edge)

    for start, end, edge in spans:
        cover(1, 0, queries - 1, start, end, edge)

    dsu = RollbackDSU(n)
    answers = [None] * queries

    def walk(o, lo, hi):
        mark = len(dsu.log)
        for u, v in buckets[o]:
            dsu.union(u, v)
        if lo == hi:
            answers[lo] = (dsu.conflicts == 0, dsu.components)
        else:
            mid = (lo + hi) // 2
            walk(2 * o, lo, mid)
            walk(2 * o + 1, mid + 1, hi)
        dsu.rollback(mark)

    walk(1, 0, queries - 1)
    return answers
""",
    bugs=(
        ("    for edge, start in opened.items():\n"
         "        if start < queries:\n"
         "            spans.append((start, queries - 1, edge))\n", ""),
        ("            if entry is None:\n                self.conflicts -= 1\n                continue\n",
         "            if entry is None:\n                continue\n"),
        ("            if start < queries:\n                spans.append((start, queries - 1, edge))\n",
         "            if start < queries:\n                spans.append((start, queries, edge))\n"),
        ("        edge = (u, v) if u <= v else (v, u)\n", "        edge = (u, v)\n"),
    ),
    api=r"""
from core import solve


def evaluate(n, events):
    return solve(n, events)
""",
    public=r"""
from api import evaluate


def test_documented_example():
    events = [("add", 0, 1), ("add", 1, 2), ("query",), ("add", 2, 0), ("query",),
              ("remove", 1, 2), ("query",)]
    assert evaluate(4, events) == [(True, 2), (False, 2), (True, 2)]


def test_edges_that_stay_forever():
    assert evaluate(3, [("query",), ("add", 0, 1), ("query",), ("add", 1, 2), ("query",)]) == [
        (True, 3), (True, 2), (True, 1)]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _snapshot(n, edges):
    colour = [-1] * n
    adjacency = [[] for _ in range(n)]
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    bipartite, components = True, 0
    for s in range(n):
        if colour[s] != -1:
            continue
        components += 1
        colour[s] = 0
        stack = [s]
        while stack:
            x = stack.pop()
            for y in adjacency[x]:
                if colour[y] == -1:
                    colour[y] = colour[x] ^ 1
                    stack.append(y)
                elif colour[y] == colour[x]:
                    bipartite = False
    return bipartite, components


def _model(n, events):
    edges = set()
    out = []
    for event in events:
        if event[0] == "query":
            out.append(_snapshot(n, edges))
        elif event[0] == "add":
            edges.add((min(event[1:]), max(event[1:])))
        else:
            edges.remove((min(event[1:]), max(event[1:])))
    return out


def _timeline(rng, n, count, loop_rate):
    present = set()
    events = []
    for _ in range(count):
        roll = rng.random()
        if roll < 0.3:
            events.append(("query",))
        elif roll < 0.55 and present:
            u, v = rng.choice(sorted(present))
            present.discard((u, v))
            events.append(("remove", v, u) if rng.random() < 0.5 else ("remove", u, v))
        else:
            u, v = rng.randrange(n), rng.randrange(n)
            if u == v and rng.random() > loop_rate:
                continue
            edge = (min(u, v), max(u, v))
            if edge in present:
                continue
            present.add(edge)
            events.append(("add", u, v))
    return events


def test_edges():
    assert evaluate(3, []) == []
    assert evaluate(3, [("add", 0, 1), ("remove", 0, 1)]) == []
    assert evaluate(0, [("query",), ("query",)]) == [(True, 0), (True, 0)]
    assert evaluate(2, [("add", 1, 1), ("query",), ("remove", 1, 1), ("query",)]) == [(False, 2), (True, 2)]
    events = [("add", 0, 1), ("query",), ("remove", 1, 0), ("query",), ("add", 1, 0), ("query",)]
    assert evaluate(2, events) == [(True, 1), (True, 2), (True, 1)]
    # two odd cycles that disappear one after the other
    events = [("add", 0, 1), ("add", 1, 2), ("add", 2, 0), ("add", 3, 3), ("query",), ("remove", 3, 3),
              ("query",), ("remove", 0, 2), ("query",), ("add", 0, 3), ("add", 3, 2), ("query",),
              ("add", 1, 3), ("query",)]
    assert evaluate(4, events) == [(False, 2), (False, 2), (True, 2), (True, 1), (False, 1)]
    for bad in ([("add", 0, 1), ("add", 1, 0)], [("remove", 0, 1)], [("add", 0, 3)], [("add", -1, 0)],
                [("add", 0, 1), ("remove", 0, 1), ("remove", 0, 1)], [("toggle", 0, 1)],
                [("query",), ("add", 0, 1), ("query",), ("add", 0, 1)]):
        with pytest.raises(ValueError):
            evaluate(3, bad)


def test_invariants():
    rng = random.Random(14101)
    for _ in range(400):
        n = rng.randint(1, 6)
        events = _timeline(rng, n, rng.randint(1, 30), 0.3)
        assert evaluate(n, events) == _model(n, events), (n, events)


def test_stress():
    rng = random.Random(14102)
    n = 60
    events = _timeline(rng, n, 2500, 0.0)
    assert evaluate(n, events) == _model(n, events)
    n = 3000
    chain = [("add", i, i + 1) for i in range(n - 1)]
    events = chain + [("query",), ("add", n - 1, 0), ("query",), ("remove", 0, 1), ("query",),
                      ("add", 2, 0), ("query",)]
    assert evaluate(n, events) == [(True, 1), (True, 1), (True, 1), (False, 1)]
""",
)

# ---------------------------------------------------------------------------------------
# 15. Tree path queries with binary lifting
# ---------------------------------------------------------------------------------------
_ho(
    "ho_15_lca_binary_lifting",
    "Path queries on weighted trees fail for deep trees, negative weights and the far "
    "half of a path. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Weighted tree path queries

`evaluate(n, edges, root, queries)` (in `src/api.py`) answers queries on a tree.

## Input
- `n >= 1` vertices `0 .. n-1`; `edges` is a list of exactly `n - 1` triples `(u, v, w)`:
  an undirected edge with integer weight `w` (negative, zero or positive).
- `root`: the vertex the tree is rooted at (only `lca` depends on it).
- `queries`: list of tuples, answered independently.

The path between `u` and `v` is the unique simple path; written from `u` to `v` it is the
vertex sequence `p[0] = u, p[1], ..., p[len] = v`, where `len` is its number of edges.

## Queries and answers
- `("lca", u, v)`: the lowest common ancestor of `u` and `v` with respect to `root`
  (the common ancestor farthest from the root; a vertex is an ancestor of itself).
- `("dist", u, v)`: the sum of the edge weights on the path (`0` when `u == v`).
- `("maxedge", u, v)`: the largest edge weight on the path, or `None` when `u == v`.
- `("kth", u, v, k)`: the vertex `p[k]` of the path from `u` to `v` (`k = 0` is `u`,
  `k = len` is `v`), or `None` when `k < 0` or `k > len`.

The result is the list of answers in query order.

Example: with `edges = [(0, 1, 4), (0, 2, -3), (1, 3, 2), (1, 4, 7), (4, 5, 1)]` and
`root = 0`: `lca(3, 5) = 1`, `dist(3, 5) = 10`, `maxedge(0, 2) = -3`,
`kth(3, 5, 2) = 4` (the path is `3, 1, 4, 5`).

## Errors
Raise `ValueError` when `n < 1`, when `root` or any vertex in an edge or query is not in
`0 .. n-1`, when `edges` does not describe a tree on all `n` vertices (wrong number of
edges, a self-loop, a repeated edge, or a disconnected graph), or when a query has an
unknown name or a wrong number of fields.

## Limits
`n` and the number of queries up to `10**5`; `O((n + q) log n)` overall. The tree can
be a single path of `n` vertices, so recursion over the depth is not acceptable.
""",
    core=r"""
from collections import deque

_NO_EDGE = float("-inf")


class TreeIndex:
    def __init__(self, n, edges, root):
        if n < 1 or not 0 <= root < n or len(edges) != n - 1:
            raise ValueError("not a rooted tree")
        adjacency = [[] for _ in range(n)]
        for u, v, w in edges:
            if not (0 <= u < n and 0 <= v < n) or u == v:
                raise ValueError("bad edge")
            adjacency[u].append((v, w))
            adjacency[v].append((u, w))
        self.n = n
        self.depth = [-1] * n
        self.dist = [0] * n
        levels = max(1, n.bit_length())
        # up[j][v]: the 2**j-th ancestor of v; heavy[j][v]: largest weight on that jump
        self.up = [[root] * n for _ in range(levels)]
        self.heavy = [[_NO_EDGE] * n for _ in range(levels)]
        self.depth[root] = 0
        reached = 1
        queue = deque([root])
        while queue:
            x = queue.popleft()
            for y, w in adjacency[x]:
                if self.depth[y] < 0:
                    self.depth[y] = self.depth[x] + 1
                    self.dist[y] = self.dist[x] + w
                    self.up[0][y] = x
                    self.heavy[0][y] = w
                    reached += 1
                    queue.append(y)
        if reached != n:
            raise ValueError("edges do not form a tree")
        for j in range(1, levels):
            below_up, below_heavy = self.up[j - 1], self.heavy[j - 1]
            here_up, here_heavy = self.up[j], self.heavy[j]
            for v in range(n):
                middle = below_up[v]
                here_up[v] = below_up[middle]
                here_heavy[v] = max(below_heavy[v], below_heavy[middle])

    def _lift(self, u, steps):
        # climb `steps` edges (steps <= depth[u]); returns (vertex, largest weight or None)
        best = None
        for j in range(len(self.up)):
            if steps >> j & 1:
                weight = self.heavy[j][u]
                if best is None or weight > best:
                    best = weight
                u = self.up[j][u]
        return u, best

    def lca(self, u, v):
        if self.depth[u] < self.depth[v]:
            u, v = v, u
        u, _ = self._lift(u, self.depth[u] - self.depth[v])
        if u == v:
            return u
        for j in range(len(self.up) - 1, -1, -1):
            if self.up[j][u] != self.up[j][v]:
                u = self.up[j][u]
                v = self.up[j][v]
        return self.up[0][u]

    def distance(self, u, v):
        top = self.lca(u, v)
        return self.dist[u] + self.dist[v] - 2 * self.dist[top]

    def max_edge(self, u, v):
        top = self.lca(u, v)
        _, left = self._lift(u, self.depth[u] - self.depth[top])
        _, right = self._lift(v, self.depth[v] - self.depth[top])
        if left is None:
            return right
        if right is None:
            return left
        return max(left, right)

    def kth(self, u, v, k):
        top = self.lca(u, v)
        up_part = self.depth[u] - self.depth[top]
        down_part = self.depth[v] - self.depth[top]
        if k < 0 or k > up_part + down_part:
            return None
        if k <= up_part:
            return self._lift(u, k)[0]
        return self._lift(v, up_part + down_part - k)[0]


_ARITY = {"lca": 3, "dist": 3, "maxedge": 3, "kth": 4}


def run(n, edges, root, queries):
    tree = TreeIndex(n, edges, root)
    answers = []
    for query in queries:
        if not query or query[0] not in _ARITY or len(query) != _ARITY[query[0]]:
            raise ValueError(f"malformed query: {query!r}")
        name, u, v = query[0], query[1], query[2]
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("vertex out of range")
        if name == "lca":
            answers.append(tree.lca(u, v))
        elif name == "dist":
            answers.append(tree.distance(u, v))
        elif name == "maxedge":
            answers.append(tree.max_edge(u, v))
        else:
            answers.append(tree.kth(u, v, query[3]))
    return answers
""",
    bugs=(
        ("        levels = max(1, n.bit_length())\n", "        levels = max(1, n.bit_length() - 1)\n"),
        ("        best = None\n        for j in range(len(self.up)):\n",
         "        best = 0\n        for j in range(len(self.up)):\n"),
        ("        return self._lift(v, up_part + down_part - k)[0]\n",
         "        return self._lift(v, k - up_part)[0]\n"),
        ("        if reached != n:\n            raise ValueError(\"edges do not form a tree\")\n", ""),
    ),
    api=r"""
from core import run


def evaluate(n, edges, root, queries):
    return run(n, edges, root, queries)
""",
    public=r"""
from api import evaluate

EDGES = [(0, 1, 4), (0, 2, -3), (1, 3, 2), (1, 4, 7), (4, 5, 1)]


def test_lca_and_distance():
    queries = [("lca", 3, 5), ("lca", 2, 5), ("lca", 4, 5), ("dist", 3, 5), ("dist", 2, 3), ("dist", 4, 4)]
    assert evaluate(6, EDGES, 0, queries) == [1, 0, 4, 10, 3, 0]


def test_max_edge_and_kth():
    queries = [("maxedge", 3, 5), ("maxedge", 0, 2), ("maxedge", 2, 2), ("kth", 3, 5, 0),
               ("kth", 3, 5, 1), ("kth", 3, 5, 2), ("kth", 3, 5, 4)]
    assert evaluate(6, EDGES, 0, queries) == [7, -3, None, 3, 1, 4, None]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _model(n, edges, root, queries):
    adjacency = [[] for _ in range(n)]
    for u, v, w in edges:
        adjacency[u].append((v, w))
        adjacency[v].append((u, w))

    def walk(source, target):
        # vertices and weights of the path source -> target
        parent = {source: None}
        stack = [source]
        while stack:
            x = stack.pop()
            for y, w in adjacency[x]:
                if y not in parent:
                    parent[y] = (x, w)
                    stack.append(y)
        nodes, weights = [target], []
        while parent[nodes[-1]] is not None:
            x, w = parent[nodes[-1]]
            nodes.append(x)
            weights.append(w)
        return nodes[::-1], weights[::-1]

    answers = []
    for query in queries:
        name, u, v = query[0], query[1], query[2]
        nodes, weights = walk(u, v)
        if name == "lca":
            to_root = set(walk(u, root)[0])
            answers.append(next(x for x in walk(v, root)[0] if x in to_root))
        elif name == "dist":
            answers.append(sum(weights))
        elif name == "maxedge":
            answers.append(max(weights) if weights else None)
        else:
            k = query[3]
            answers.append(nodes[k] if 0 <= k < len(nodes) else None)
    return answers


def _random_tree(rng, n, lo, hi, chain_bias):
    order = list(range(n))
    rng.shuffle(order)
    edges = []
    for i in range(1, n):
        j = i - 1 if rng.random() < chain_bias else rng.randrange(i)
        pair = (order[i], order[j]) if rng.random() < 0.5 else (order[j], order[i])
        edges.append((pair[0], pair[1], rng.randint(lo, hi)))
    rng.shuffle(edges)
    return edges


def _random_queries(rng, n, count):
    queries = []
    for _ in range(count):
        u, v = rng.randrange(n), rng.randrange(n)
        name = rng.choice(("lca", "dist", "maxedge", "kth", "kth"))
        queries.append((name, u, v, rng.randint(-1, n)) if name == "kth" else (name, u, v))
    return queries


def test_edges():
    assert evaluate(1, [], 0, [("lca", 0, 0), ("dist", 0, 0), ("maxedge", 0, 0), ("kth", 0, 0, 0),
                               ("kth", 0, 0, 1), ("kth", 0, 0, -1)]) == [0, 0, None, 0, None, None]
    path = [(0, 1, -5), (1, 2, -2), (2, 3, -9), (3, 4, -1), (4, 5, -4), (5, 6, -7)]
    queries = [("maxedge", 0, 6), ("maxedge", 6, 2), ("dist", 6, 0), ("lca", 6, 5), ("lca", 0, 6),
               ("kth", 0, 6, 6), ("kth", 6, 0, 5), ("kth", 2, 5, 3), ("kth", 5, 2, 4), ("kth", 6, 0, 7)]
    assert evaluate(7, path, 3, queries) == [-1, -1, -28, 5, 3, 6, 1, 5, None, None]
    edges = [(0, 1, 4), (0, 2, -3), (1, 3, 2), (1, 4, 7), (4, 5, 1)]
    assert evaluate(6, edges, 0, [("kth", 3, 5, 3), ("kth", 2, 5, 3), ("kth", 2, 5, 4), ("kth", 5, 2, 1)]) == [5, 4, 5, 4]
    assert evaluate(6, edges, 5, [("lca", 3, 2), ("lca", 0, 3), ("lca", 5, 2), ("dist", 3, 2)]) == [1, 1, 5, 3]
    assert evaluate(2, [(1, 0, 0)], 1, [("maxedge", 0, 1), ("dist", 0, 1), ("lca", 0, 1)]) == [0, 0, 1]


def test_errors():
    good = [(0, 1, 1), (1, 2, 1)]
    for args in ((0, [], 0, []), (3, good, 3, []), (3, good, -1, []), (3, good[:1], 0, []),
                 (3, [(0, 1, 1), (0, 1, 2)], 0, []), (3, [(0, 1, 1), (2, 2, 1)], 0, []),
                 (4, [(0, 1, 1), (1, 2, 1), (2, 0, 1)], 0, []), (3, [(0, 1, 1), (1, 3, 1)], 0, []),
                 (3, good, 0, [("lca", 0, 3)]), (3, good, 0, [("dist", -1, 0)]),
                 (3, good, 0, [("path", 0, 1)]), (3, good, 0, [("kth", 0, 1)]), (3, good, 0, [("lca", 0, 1, 2)])):
        with pytest.raises(ValueError):
            evaluate(*args)


def test_invariants():
    rng = random.Random(15101)
    for _ in range(250):
        n = rng.randint(1, 10)
        lo, hi = rng.choice(((-9, 9), (-9, -1), (0, 5)))
        edges = _random_tree(rng, n, lo, hi, rng.choice((0.0, 0.5, 1.0)))
        root = rng.randrange(n)
        queries = _random_queries(rng, n, 12)
        assert evaluate(n, edges, root, queries) == _model(n, edges, root, queries), (n, edges, root, queries)


def test_stress():
    rng = random.Random(15102)
    n = 5000
    weights = [rng.randint(-10**6, 10**6) for _ in range(n - 1)]
    edges = [(i + 1, i, weights[i]) for i in range(n - 1)]
    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)
    queries, want = [], []
    for _ in range(600):
        u, v = rng.randrange(n), rng.randrange(n)
        k = rng.randint(0, n)
        lo, hi = min(u, v), max(u, v)
        queries += [("lca", u, v), ("dist", u, v), ("maxedge", u, v), ("kth", u, v, k)]
        step = k if u <= v else -k
        want += [lo, prefix[hi] - prefix[lo], max(weights[lo:hi]) if lo < hi else None,
                 u + step if k <= hi - lo else None]
    assert evaluate(n, edges, 0, queries) == want
    edges = _random_tree(rng, 400, -50, 50, 0.7)
    queries = _random_queries(rng, 400, 150)
    assert evaluate(400, edges, 17, queries) == _model(400, edges, 17, queries)
""",
)

# ---------------------------------------------------------------------------------------
# 16. Bounded knapsack with canonical reconstruction
# ---------------------------------------------------------------------------------------
_ho(
    "ho_16_knapsack_bounded_recon",
    "The packing optimiser ignores stock limits and reports a non-canonical item mix. "
    "Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Bounded knapsack with a canonical answer

`evaluate(capacity, items)` (in `src/api.py`) packs a knapsack.

## Input
- `capacity`: integer `>= 0`.
- `items`: list of `(weight, value, limit)` triples of integers with `weight >= 1`,
  `value >= 0`, `limit >= 0`. Item `i` may be taken `0 .. limit` times.

The input must not be mutated.

## Output
A tuple `(max_value, counts)`:
- `counts` is a list with one integer per item (`0 <= counts[i] <= limit[i]`) whose
  total weight `sum(counts[i] * weight[i])` does not exceed `capacity`;
- `max_value = sum(counts[i] * value[i])` is the largest value any such list achieves;
- among all lists achieving `max_value`, `counts` is the lexicographically smallest one
  (compare as Python lists: as few copies of item 0 as possible, then as few of item 1
  as possible, and so on).

Example: `evaluate(10, [(3, 4, 2), (2, 3, 1), (4, 5, 3)]) == (13, [0, 1, 2])`
(`[2, 0, 1]` also reaches 13 but is lexicographically larger).
`evaluate(7, []) == (0, [])`.

## Errors
Raise `ValueError` when `capacity < 0` or an item has `weight < 1`, `value < 0` or
`limit < 0`.

## Limits
Up to 100 items, `capacity <= 5000`, `limit <= 50`.
""",
    core=r"""
def solve(capacity, items):
    if capacity < 0:
        raise ValueError("negative capacity")
    for weight, value, limit in items:
        if weight < 1 or value < 0 or limit < 0:
            raise ValueError("invalid item")
    n = len(items)
    # best[i][cap]: largest value obtainable from items i, i+1, ... with capacity cap
    best = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        weight, value, limit = items[i]
        after = best[i + 1]
        row = best[i]
        for cap in range(capacity + 1):
            top = after[cap]
            most = min(limit, cap // weight)
            for k in range(1, most + 1):
                candidate = k * value + after[cap - k * weight]
                if candidate > top:
                    top = candidate
            row[cap] = top
    counts = []
    cap = capacity
    for i in range(n):
        weight, value, limit = items[i]
        # the smallest multiplicity that still reaches the optimum keeps the list minimal
        for k in range(min(limit, cap // weight) + 1):
            if k * value + best[i + 1][cap - k * weight] == best[i][cap]:
                counts.append(k)
                cap -= k * weight
                break
    return best[0][capacity], counts
""",
    bugs=(
        ("            most = min(limit, cap // weight)\n", "            most = cap // weight\n"),
        ("        for k in range(min(limit, cap // weight) + 1):\n",
         "        for k in range(cap // weight, -1, -1):\n"),
        ("        if weight < 1 or value < 0 or limit < 0:\n", "        if weight < 0 or value < 0:\n"),
    ),
    api=r"""
from core import solve


def evaluate(capacity, items):
    return solve(capacity, items)
""",
    public=r"""
from api import evaluate


def test_limits_are_respected():
    assert evaluate(5, [(2, 3, 1), (3, 4, 1)]) == (7, [1, 1])
    assert evaluate(9, [(2, 5, 2), (5, 6, 1)]) == (16, [2, 1])


def test_ties_resolve_to_the_smallest_list():
    assert evaluate(10, [(3, 4, 2), (2, 3, 1), (4, 5, 3)]) == (13, [0, 1, 2])
""",
    hidden=r"""
import random
from itertools import product

import pytest

from api import evaluate


def _brute(capacity, items):
    best = None
    for counts in product(*(range(limit + 1) for _, _, limit in items)):
        if sum(c * w for c, (w, _, _) in zip(counts, items)) > capacity:
            continue
        key = (-sum(c * v for c, (_, v, _) in zip(counts, items)), list(counts))
        if best is None or key < best:
            best = key
    return -best[0], best[1]


def test_edges():
    assert evaluate(0, []) == (0, [])
    assert evaluate(7, []) == (0, [])
    assert evaluate(0, [(1, 5, 3)]) == (0, [0])
    assert evaluate(10, [(1, 0, 5), (2, 0, 5)]) == (0, [0, 0])
    assert evaluate(10, [(3, 7, 0), (4, 1, 9)]) == (2, [0, 2])
    assert evaluate(6, [(2, 2, 3), (3, 3, 2), (1, 1, 6)]) == (6, [0, 0, 6])
    assert evaluate(6, [(1, 1, 6), (3, 3, 2), (2, 2, 3)]) == (6, [0, 0, 3])
    assert evaluate(7, [(7, 10, 1), (7, 10, 1), (1, 0, 1)]) == (10, [0, 1, 0])
    assert evaluate(100, [(5, 1, 50), (7, 2, 50)]) == (28, [0, 14])
    assert evaluate(3, [(5, 100, 4)]) == (0, [0])
    items = [(2, 3, 1), (3, 4, 1)]
    evaluate(5, items)
    assert items == [(2, 3, 1), (3, 4, 1)]
    for capacity, bad in ((-1, []), (5, [(0, 1, 1)]), (5, [(-2, 1, 1)]), (5, [(1, -1, 1)]),
                          (5, [(1, 1, -1)]), (5, [(1, 1, 1), (0, 0, 0)])):
        with pytest.raises(ValueError):
            evaluate(capacity, bad)


def test_invariants():
    rng = random.Random(16101)
    for _ in range(300):
        items = [(rng.randint(1, 6), rng.randint(0, 6), rng.randint(0, 3))
                 for _ in range(rng.randint(1, 5))]
        if rng.random() < 0.4:
            # proportional values create many ties
            items = [(w, 2 * w, limit) for w, _, limit in items]
        capacity = rng.randint(0, 20)
        assert evaluate(capacity, items) == _brute(capacity, items), (capacity, items)


def test_stress():
    rng = random.Random(16102)
    items = [(rng.randint(1, 40), rng.randint(0, 500), rng.randint(0, 6)) for _ in range(30)]
    capacity = 600
    value, counts = evaluate(capacity, items)
    assert len(counts) == 30 and all(0 <= c <= item[2] for c, item in zip(counts, items))
    assert sum(c * item[0] for c, item in zip(counts, items)) <= capacity
    assert sum(c * item[1] for c, item in zip(counts, items)) == value
    # classic bounded DP over the flattened copies gives the same optimum
    best = [0] * (capacity + 1)
    for weight, worth, limit in items:
        for _ in range(limit):
            for cap in range(capacity, weight - 1, -1):
                if best[cap - weight] + worth > best[cap]:
                    best[cap] = best[cap - weight] + worth
    assert value == best[capacity]
    # forcing fewer copies of the first used item must lose value or break the limit
    first = next(i for i, c in enumerate(counts) if c)
    capped = [item if i != first else (item[0], item[1], counts[first] - 1) for i, item in enumerate(items)]
    assert evaluate(capacity, capped)[0] < value or evaluate(capacity, capped)[1][:first] > counts[:first]
    uniform = [(3, 6, 50)] * 40
    assert evaluate(1000, uniform) == (1998, [0] * 33 + [33] + [50] * 6)
""",
)

# ---------------------------------------------------------------------------------------
# 17. Longest strictly increasing subsequence: length, count, smallest witness
# ---------------------------------------------------------------------------------------
_ho(
    "ho_17_lis_patience_count",
    "The increasing-subsequence analyser treats equal values as increasing, undercounts "
    "optimal subsequences and returns a non-minimal witness. Repair src/core.py so that "
    "evaluate() satisfies docs/spec.md.",
    spec=r"""
# Longest strictly increasing subsequence

`evaluate(seq, mod=1_000_000_007)` (in `src/api.py`) analyses a list of integers `seq`
(not mutated). A subsequence is obtained by choosing positions `i1 < i2 < ... < ik`; it
is strictly increasing when `seq[i1] < seq[i2] < ... < seq[ik]` (equal neighbours are
not allowed).

## Output
A tuple `(length, count, witness)`:
- `length`: the largest `k` for which a strictly increasing subsequence of `k` elements
  exists (`0` for an empty list).
- `count`: the number of different position sets `{i1, ..., ik}` with `k == length`
  that are strictly increasing subsequences, reduced modulo `mod` (`mod >= 1`).
  Two position sets are different even if they spell the same values. For the empty
  list there is exactly one (the empty set), so the count is `1 % mod`.
- `witness`: among all strictly increasing subsequences of that maximal length, the
  lexicographically smallest list of values.

Examples:
- `evaluate([3, 1, 2, 5, 4]) == (3, 2, [1, 2, 4])`
- `evaluate([2, 2, 2]) == (1, 3, [2])`
- `evaluate([]) == (0, 1, [])`

## Errors
Raise `ValueError` when `mod < 1`.

## Limits
`len(seq) <= 10**5`, values up to `10**18` in magnitude; the whole computation must run
in `O(n log n)`.
""",
    core=r"""
def _combine(a, b):
    # summaries are (best length, number of ways); longer wins, equal lengths add up
    if a[0] > b[0]:
        return a
    if b[0] > a[0]:
        return b
    return (a[0], a[1] + b[1])


def _ending_at(seq, mod):
    # for every position: (longest strictly increasing run ending there, number of such runs % mod)
    rank = {value: r for r, value in enumerate(sorted(set(seq)), start=1)}
    size = len(rank)
    tree = [(0, 0)] * (size + 1)
    result = []
    for value in seq:
        r = rank[value]
        best = (0, 1)
        i = r - 1
        while i > 0:
            best = _combine(best, tree[i])
            i -= i & -i
        entry = (best[0] + 1, best[1] % mod)
        result.append(entry)
        i = r
        while i <= size:
            tree[i] = _combine(tree[i], entry)
            i += i & -i
    return result


def analyse(seq, mod):
    if mod < 1:
        raise ValueError("mod must be positive")
    if not seq:
        return 0, 1 % mod, []
    ends = _ending_at(seq, mod)
    starts = _ending_at([-value for value in reversed(seq)], mod)[::-1]
    length = max(entry[0] for entry in ends)
    count = sum(entry[1] for entry in ends if entry[0] == length) % mod

    # positions that lie on at least one optimal subsequence, grouped by their rank in it
    levels = [[] for _ in range(length + 1)]
    for i in range(len(seq)):
        if ends[i][0] + starts[i][0] - 1 == length:
            levels[ends[i][0]].append(i)
    witness = []
    last = -1
    for level in range(1, length + 1):
        pick = None
        for i in levels[level]:
            if i > last and (not witness or seq[i] > witness[-1]):
                if pick is None or seq[i] < seq[pick]:
                    pick = i
        witness.append(seq[pick])
        last = pick
    return length, count, witness
""",
    bugs=(
        ("        i = r - 1\n", "        i = r\n"),
        ("    return (a[0], a[1] + b[1])\n", "    return a\n"),
        ("                if pick is None or seq[i] < seq[pick]:\n", "                if pick is None:\n"),
    ),
    api=r"""
from core import analyse


def evaluate(seq, mod=1_000_000_007):
    return analyse(seq, mod)
""",
    public=r"""
from api import evaluate


def test_documented_example():
    assert evaluate([3, 1, 2, 5, 4]) == (3, 2, [1, 2, 4])


def test_equal_values_do_not_increase():
    assert evaluate([2, 2, 2]) == (1, 3, [2])


def test_empty_sequence():
    assert evaluate([]) == (0, 1, [])
""",
    hidden=r"""
import bisect
import random
from itertools import combinations

import pytest

from api import evaluate


def _brute(seq, mod):
    n = len(seq)
    length = 0
    for size in range(n, 0, -1):
        if any(all(seq[a] < seq[b] for a, b in zip(c, c[1:])) for c in combinations(range(n), size)):
            length = size
            break
    winners = [[seq[i] for i in c] for c in combinations(range(n), length)
               if all(seq[a] < seq[b] for a, b in zip(c, c[1:]))]
    return length, len(winners) % mod, min(winners)


def test_edges():
    assert evaluate([]) == (0, 1, [])
    assert evaluate([], mod=1) == (0, 0, [])
    assert evaluate([7]) == (1, 1, [7])
    assert evaluate([5, 4, 3, 3, 1]) == (1, 5, [1])
    assert evaluate([1, 2, 3, 4]) == (4, 1, [1, 2, 3, 4])
    assert evaluate([1, 1, 2, 2, 3, 3]) == (3, 8, [1, 2, 3])
    assert evaluate([1, 1, 2, 2, 3, 3], mod=5) == (3, 3, [1, 2, 3])
    assert evaluate([1, 1, 2, 2, 3, 3], mod=1) == (3, 0, [1, 2, 3])
    # the globally smallest value cannot start an optimal subsequence here
    assert evaluate([5, 6, 7, 1, 2]) == (3, 1, [5, 6, 7])
    assert evaluate([2, 9, 3, 1, 8, 4]) == (3, 2, [2, 3, 4])
    assert evaluate([4, 10, 5, 1, 6, 11, 2]) == (4, 1, [4, 5, 6, 11])
    assert evaluate([3, 4, 1, 5, 2, 6]) == (4, 1, [3, 4, 5, 6])
    assert evaluate([-10**18, 10**18, 0, -5, 3]) == (3, 2, [-10**18, -5, 3])
    seq = [3, 1, 2]
    assert evaluate(seq) == (2, 1, [1, 2]) and seq == [3, 1, 2]
    for mod in (0, -7):
        with pytest.raises(ValueError):
            evaluate([1, 2], mod=mod)


def test_invariants():
    rng = random.Random(17101)
    for _ in range(500):
        n = rng.randint(1, 9)
        hi = rng.choice((2, 4, 9, 50))
        seq = [rng.randint(0, hi) for _ in range(n)]
        mod = rng.choice((1_000_000_007, 3, 2))
        assert evaluate(seq, mod) == _brute(seq, mod), (seq, mod)


def test_stress():
    mod = 998244353
    blocks, width = 700, 10
    seq = [block * 1000 + width - 1 - offset for block in range(blocks) for offset in range(width)]
    assert evaluate(seq, mod) == (blocks, pow(width, blocks, mod), [block * 1000 for block in range(blocks)])
    rising = list(range(-3000, 3000))
    assert evaluate(rising) == (6000, 1, rising)
    assert evaluate([9] * 5000, 1000) == (1, 0, [9])
    rng = random.Random(17102)
    seq = [rng.randint(0, 10**6) for _ in range(6000)]
    length, count, witness = evaluate(seq)
    tails = []
    for value in seq:
        at = bisect.bisect_left(tails, value)
        tails[at:at + 1] = [value]
    assert length == len(tails) == len(witness) and 0 <= count < 1_000_000_007
    assert all(a < b for a, b in zip(witness, witness[1:]))
    position = -1
    for value in witness:
        position = seq.index(value, position + 1)
""",
)

# ---------------------------------------------------------------------------------------
# 18. Damerau-Levenshtein vs optimal string alignment
# ---------------------------------------------------------------------------------------
_ho(
    "ho_18_damerau_osa_edit",
    "The edit-distance module conflates the restricted and the unrestricted transposition "
    "distance and emits edit scripts that do not replay. Repair src/core.py so that "
    "evaluate() satisfies docs/spec.md.",
    spec=r"""
# Two transposition-aware edit distances and an edit script

`evaluate(a, b)` (in `src/api.py`) compares two strings and returns a dict with exactly
three keys: `"osa"`, `"damerau"` and `"script"`.

## Edit operations
All operations act on the current string `s` (0-based positions) and cost 1 each:
- `("ins", i, ch)`: insert the single character `ch` so that it becomes `s[i]`
  (`0 <= i <= len(s)`);
- `("del", i)`: delete `s[i]` (`0 <= i < len(s)`);
- `("sub", i, ch)`: replace `s[i]` by the single character `ch` (`0 <= i < len(s)`);
- `("swap", i)`: exchange the adjacent characters `s[i]` and `s[i+1]`
  (`0 <= i < len(s) - 1`).

## `"damerau"`: unrestricted Damerau-Levenshtein distance
The minimum number of operations in any sequence that turns `a` into `b`, each
operation being applied to the result of the previous one. Positions may be edited any
number of times; for instance `"ca" -> "abc"` costs 2 (`swap` giving `"ac"`, then insert
`b` in the middle).

## `"osa"`: optimal string alignment (restricted) distance
Defined by the recurrence over prefixes (`D[i][j]` for `a[:i]`, `b[:j]`):
`D[i][0] = i`, `D[0][j] = j`, and otherwise the minimum of
- `D[i-1][j] + 1`, `D[i][j-1] + 1`,
- `D[i-1][j-1] + (0 if a[i-1] == b[j-1] else 1)`,
- `D[i-2][j-2] + 1`, allowed only when `i >= 2`, `j >= 2`, `a[i-1] == b[j-2]` **and**
  `a[i-2] == b[j-1]`.

`osa = D[len(a)][len(b)]`. It never edits a transposed pair again, so
`osa("ca", "abc") == 3`. Always `damerau <= osa`.

## `"script"`
A list of operation tuples (exactly the shapes above) of length `damerau` that turns
`a` into `b` when applied in order. Any such minimal script is accepted.

Example: `evaluate("ca", "abc")` may return
`{"osa": 3, "damerau": 2, "script": [("swap", 0), ("ins", 1, "b")]}`.

## Limits
Strings up to 400 characters (any characters); `O(len(a) * len(b))` time.
""",
    core=r"""
def osa_distance(a, b):
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, d[i - 2][j - 2] + 1)
            d[i][j] = best
    return d[la][lb]


def _damerau_table(a, b):
    la, lb = len(a), len(b)
    inf = la + lb + 1
    # d[i + 1][j + 1] is the distance between a[:i] and b[:j]; row 0 and column 0 are sentinels
    d = [[inf] * (lb + 2) for _ in range(la + 2)]
    for i in range(la + 1):
        d[i + 1][1] = i
    for j in range(lb + 1):
        d[1][j + 1] = j
    last_row = {}
    for i in range(1, la + 1):
        last_col = 0
        for j in range(1, lb + 1):
            k = last_row.get(b[j - 1], 0)   # last row before i whose character equals b[j-1]
            l = last_col                    # last column before j whose character equals a[i-1]
            cost = 1
            if a[i - 1] == b[j - 1]:
                cost = 0
                last_col = j
            # transposing a[k-1] and a[i-1]: delete what lies between them, swap, re-insert
            transposed = d[k][l] + (i - k - 1) + 1 + (j - l - 1)
            d[i + 1][j + 1] = min(d[i][j] + cost, d[i + 1][j] + 1, d[i][j + 1] + 1, transposed)
        last_row[a[i - 1]] = i
    return d


def damerau_distance(a, b):
    return _damerau_table(a, b)[len(a) + 1][len(b) + 1]


def edit_script(a, b):
    d = _damerau_table(a, b)
    blocks = []
    i, j = len(a), len(b)
    while i > 0 or j > 0:
        here = d[i + 1][j + 1]
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if here == d[i][j] + cost:
                blocks.append(("keep",) if cost == 0 else ("sub", b[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and here == d[i][j + 1] + 1:
            blocks.append(("del",))
            i -= 1
            continue
        if j > 0 and here == d[i + 1][j] + 1:
            blocks.append(("ins", b[j - 1]))
            j -= 1
            continue
        k = a.rfind(b[j - 1], 0, i - 1) + 1
        l = b.rfind(a[i - 1], 0, j - 1) + 1
        blocks.append(("swap", i - k - 1, b[l:j - 1]))
        i, j = k - 1, l - 1
    blocks.reverse()

    # replay the alignment left to right; `at` is the position of the next untouched character
    ops = []
    at = 0
    for block in blocks:
        kind = block[0]
        if kind == "keep":
            at += 1
        elif kind == "sub":
            ops.append(("sub", at, block[1]))
            at += 1
        elif kind == "del":
            ops.append(("del", at))
        elif kind == "ins":
            ops.append(("ins", at, block[1]))
            at += 1
        else:
            _, gap, inserted = block
            for _ in range(gap):
                ops.append(("del", at + 1))
            ops.append(("swap", at))
            for offset, ch in enumerate(inserted):
                ops.append(("ins", at + 1 + offset, ch))
            at += 2 + len(inserted)
    return ops


def compare(a, b):
    return {"osa": osa_distance(a, b), "damerau": damerau_distance(a, b), "script": edit_script(a, b)}
""",
    bugs=(
        ("            transposed = d[k][l] + (i - k - 1) + 1 + (j - l - 1)\n",
         "            transposed = d[k][l] + 1 if (k == i - 1 and l == j - 1) else inf\n"),
        ("            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:\n",
         "            if i > 1 and j > 1 and a[i - 1] == b[j - 2]:\n"),
        ("            ops.append((\"ins\", at, block[1]))\n            at += 1\n",
         "            ops.append((\"ins\", at, block[1]))\n"),
    ),
    api=r"""
from core import compare


def evaluate(a, b):
    return compare(a, b)
""",
    public=r"""
from api import evaluate


def _replay(text, script):
    chars = list(text)
    for op in script:
        if op[0] == "ins":
            chars.insert(op[1], op[2])
        elif op[0] == "del":
            del chars[op[1]]
        elif op[0] == "sub":
            chars[op[1]] = op[2]
        else:
            chars[op[1]], chars[op[1] + 1] = chars[op[1] + 1], chars[op[1]]
    return "".join(chars)


def test_the_two_distances_differ():
    out = evaluate("ca", "abc")
    assert (out["osa"], out["damerau"]) == (3, 2)


def test_plain_edits_replay():
    out = evaluate("kitten", "sitting")
    assert (out["osa"], out["damerau"], len(out["script"])) == (3, 3, 3)
    assert _replay("kitten", out["script"]) == "sitting"


def test_adjacent_swap():
    out = evaluate("abcd", "acbd")
    assert (out["osa"], out["damerau"], len(out["script"])) == (1, 1, 1)
    assert _replay("abcd", out["script"]) == "acbd"
""",
    hidden=r"""
import random
from functools import lru_cache
from itertools import product

from api import evaluate


def _replay(text, script):
    chars = list(text)
    for op in script:
        assert isinstance(op, tuple), op
        if op[0] == "ins":
            assert len(op) == 3 and 0 <= op[1] <= len(chars) and len(op[2]) == 1, op
            chars.insert(op[1], op[2])
        elif op[0] == "del":
            assert len(op) == 2 and 0 <= op[1] < len(chars), op
            del chars[op[1]]
        elif op[0] == "sub":
            assert len(op) == 3 and 0 <= op[1] < len(chars) and len(op[2]) == 1, op
            chars[op[1]] = op[2]
        else:
            assert op[0] == "swap" and len(op) == 2 and 0 <= op[1] < len(chars) - 1, op
            chars[op[1]], chars[op[1] + 1] = chars[op[1] + 1], chars[op[1]]
    return "".join(chars)


def _reach(source, alphabet, limit):
    # breadth-first search over single edit operations
    dist = {source: 0}
    frontier = [source]
    while frontier:
        fresh = []
        for s in frontier:
            near = set()
            for i in range(len(s)):
                near.add(s[:i] + s[i + 1:])
                for ch in alphabet:
                    near.add(s[:i] + ch + s[i + 1:])
                if i + 1 < len(s):
                    near.add(s[:i] + s[i + 1] + s[i] + s[i + 2:])
            if len(s) < limit:
                for i in range(len(s) + 1):
                    for ch in alphabet:
                        near.add(s[:i] + ch + s[i:])
            for t in near:
                if t not in dist:
                    dist[t] = dist[s] + 1
                    fresh.append(t)
        frontier = fresh
    return dist


def _osa(a, b):
    @lru_cache(maxsize=None)
    def go(i, j):
        if i == 0 or j == 0:
            return i + j
        best = min(go(i - 1, j) + 1, go(i, j - 1) + 1, go(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
        if i >= 2 and j >= 2 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
            best = min(best, go(i - 2, j - 2) + 1)
        return best
    return go(len(a), len(b))


def _check(a, b, damerau):
    out = evaluate(a, b)
    assert set(out) == {"osa", "damerau", "script"}
    assert out["damerau"] == damerau, (a, b)
    assert out["osa"] == _osa(a, b), (a, b)
    assert isinstance(out["script"], list) and len(out["script"]) == damerau, (a, b)
    assert _replay(a, out["script"]) == b, (a, b, out["script"])


def test_edges():
    _check("", "", 0)
    _check("", "abc", 3)
    _check("abc", "", 3)
    _check("same", "same", 0)
    _check("ab", "ba", 1)
    _check("ca", "abc", 2)
    _check("abc", "ca", 2)
    _check("a cat", "an act", 2)
    _check("abcdef", "badcfe", 3)
    _check("xaby", "xbcay", 2)
    _check("aaaa", "aa", 2)
    _check("ab", "bca", 2)
    _check("\u00e9a", "a\u00e9", 1)
    assert evaluate("ca", "abc")["osa"] == 3
    assert evaluate("abc", "ca")["osa"] == 3
    assert evaluate("ab", "bca")["osa"] == 3
    assert evaluate("abcd", "badc")["osa"] == 2
    assert evaluate("ac", "cba")["osa"] == 3
    assert evaluate("xca", "xabc")["osa"] == 3
    assert evaluate("aab", "aba")["osa"] == 1


def test_invariants():
    words = ["".join(w) for size in range(6) for w in product("ab", repeat=size)]
    rng = random.Random(18101)
    for source in rng.sample(words, 22):
        dist = _reach(source, "ab", 6)
        for target in words:
            _check(source, target, dist[target])
    words3 = ["".join(w) for size in range(5) for w in product("abc", repeat=size)]
    for source in rng.sample(words3, 8):
        dist = _reach(source, "abc", 5)
        for target in rng.sample(words3, 40):
            _check(source, target, dist[target])


def test_stress():
    rng = random.Random(18102)
    a = "".join(rng.choice("abcd") for _ in range(130))
    b = list(a)
    for _ in range(40):
        roll = rng.random()
        i = rng.randrange(len(b) - 1)
        if roll < 0.4:
            b[i], b[i + 1] = b[i + 1], b[i]
        elif roll < 0.6:
            del b[i]
        elif roll < 0.8:
            b.insert(i, rng.choice("abcd"))
        else:
            b[i] = rng.choice("abcd")
    b = "".join(b)
    out = evaluate(a, b)
    assert out["damerau"] <= out["osa"] <= 40 and out["osa"] == _osa(a, b)
    assert len(out["script"]) == out["damerau"] and _replay(a, out["script"]) == b
    back = evaluate(b, a)
    assert back["damerau"] == out["damerau"] and back["osa"] == out["osa"]
    rotated = evaluate("ab" * 100, "ba" * 100)
    assert (rotated["osa"], rotated["damerau"], len(rotated["script"])) == (2, 2, 2)
    assert _replay("ab" * 100, rotated["script"]) == "ba" * 100
""",
)

# ---------------------------------------------------------------------------------------
# 19. Matrix chain multiplication with canonical parenthesisation
# ---------------------------------------------------------------------------------------
_ho(
    "ho_19_matrix_chain_parens",
    "The matrix-chain planner reports costs that are too low and breaks ties the wrong "
    "way. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Optimal matrix chain order

`evaluate(dims)` (in `src/api.py`) plans the multiplication of a chain of matrices
`A1 * A2 * ... * An`, where `Ai` has `dims[i-1]` rows and `dims[i]` columns
(`n = len(dims) - 1`). Multiplying a `p x q` matrix by a `q x r` matrix costs
`p * q * r` scalar multiplications.

## Output
A tuple `(min_cost, plan)`:
- `min_cost`: the minimum total number of scalar multiplications over all ways to
  parenthesise the chain (`0` for a single matrix).
- `plan`: the canonical optimal parenthesisation as a string. A single matrix `Ai` is
  written `Ai` (1-based index, e.g. `A1`). A product whose last multiplication combines
  the left part `X` (covering `Ai..Ak`) with the right part `Y` (covering `Ak+1..Aj`)
  is written `(X Y)`: an opening parenthesis, `X`, one space, `Y`, a closing
  parenthesis. So the whole chain is wrapped in parentheses whenever `n >= 2`.

Tie-break (applied at every level, top-down): for a sub-chain `Ai..Aj`, among all split
points `k` (`i <= k < j`) for which "optimal cost of `Ai..Ak`" + "optimal cost of
`Ak+1..Aj`" + cost of the final multiplication equals the optimal cost of `Ai..Aj`,
use the smallest `k`; then format both parts by the same rule.

Examples:
- `evaluate([40, 20, 30, 10, 30]) == (26000, "((A1 (A2 A3)) A4)")`
- `evaluate([10, 20]) == (0, "A1")`
- `evaluate([2, 2, 2, 2]) == (16, "(A1 (A2 A3))")`

## Errors
Raise `ValueError` when `len(dims) < 2` or any dimension is `< 1`.

## Limits
Up to 150 matrices, dimensions up to `10**6`; `O(n^3)` time, exact integers.
""",
    core=r"""
def solve(dims):
    if len(dims) < 2:
        raise ValueError("need at least one matrix")
    for d in dims:
        if d < 1:
            raise ValueError("dimensions must be positive")
    n = len(dims) - 1
    # cost[i][j] / split[i][j] describe the sub-chain of matrices i..j (0-based, inclusive)
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best = None
            where = i
            for k in range(i, j):
                candidate = cost[i][k] + cost[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if best is None or candidate < best:
                    best = candidate
                    where = k
            cost[i][j] = best
            split[i][j] = where

    def render(i, j):
        if i == j:
            return f"A{i + 1}"
        k = split[i][j]
        return "(" + render(i, k) + " " + render(k + 1, j) + ")"

    return cost[0][n - 1], render(0, n - 1)
""",
    bugs=(
        ("    for length in range(2, n + 1):\n"
         "        for i in range(0, n - length + 1):\n"
         "            j = i + length - 1\n",
         "    for i in range(0, n - 1):\n"
         "        for j in range(i + 1, n):\n"),
        ("                if best is None or candidate < best:\n",
         "                if best is None or candidate <= best:\n"),
        ("        if d < 1:\n", "        if d < 0:\n"),
    ),
    api=r"""
from core import solve


def evaluate(dims):
    return solve(dims)
""",
    public=r"""
from api import evaluate


def test_three_matrices():
    assert evaluate([5, 60, 30, 10]) == (10500, "((A1 A2) A3)")


def test_classic_chain():
    assert evaluate([40, 20, 30, 10, 30]) == (26000, "((A1 (A2 A3)) A4)")


def test_single_matrix():
    assert evaluate([10, 20]) == (0, "A1")
""",
    hidden=r"""
import random
from functools import lru_cache

import pytest

from api import evaluate


def _reference(dims):
    dims = tuple(dims)

    @lru_cache(maxsize=None)
    def go(i, j):
        if i == j:
            return 0, f"A{i + 1}"
        options = []
        for k in range(i, j):
            left, right = go(i, k), go(k + 1, j)
            options.append((left[0] + right[0] + dims[i] * dims[k + 1] * dims[j + 1], k))
        total, k = min(options)
        return total, "(" + go(i, k)[1] + " " + go(k + 1, j)[1] + ")"

    return go(0, len(dims) - 2)


def _all_costs(dims, i, j):
    # every achievable cost of the sub-chain i..j, by exhaustive enumeration
    if i == j:
        return {0}
    found = set()
    for k in range(i, j):
        last = dims[i] * dims[k + 1] * dims[j + 1]
        for a in _all_costs(dims, i, k):
            for b in _all_costs(dims, k + 1, j):
                found.add(a + b + last)
    return found


def test_edges():
    assert evaluate([7, 3]) == (0, "A1")
    assert evaluate([1, 1]) == (0, "A1")
    assert evaluate([2, 3, 4]) == (24, "(A1 A2)")
    assert evaluate([2, 2, 2, 2]) == (16, "(A1 (A2 A3))")
    assert evaluate([2, 2, 2, 2, 2]) == (24, "(A1 (A2 (A3 A4)))")
    assert evaluate([1, 5, 1, 5, 1]) == (11, "((A1 A2) (A3 A4))")
    assert evaluate([10, 1, 10, 1, 10]) == (120, "(A1 ((A2 A3) A4))")
    assert evaluate([3, 1, 1, 1, 3]) == (13, "(A1 ((A2 A3) A4))")
    assert evaluate([10**6, 10**6, 10**6, 10**6]) == (2 * 10**18, "(A1 (A2 A3))")
    assert evaluate((5, 60, 30, 10)) == (10500, "((A1 A2) A3)")
    for bad in ([], [5], [3, 0, 2], [3, -1], [0, 4]):
        with pytest.raises(ValueError):
            evaluate(bad)


def test_invariants():
    rng = random.Random(19101)
    for _ in range(300):
        n = rng.randint(1, 7)
        hi = rng.choice((2, 3, 9, 40))
        dims = [rng.randint(1, hi) for _ in range(n + 1)]
        cost, plan = evaluate(dims)
        assert cost == min(_all_costs(dims, 0, n - 1)), dims
        assert (cost, plan) == _reference(dims), dims


def test_stress():
    rng = random.Random(19102)
    dims = [rng.randint(1, 60) for _ in range(71)]
    assert evaluate(dims) == _reference(dims)
    cost, plan = evaluate([3] * 61)
    assert cost == 59 * 27
    assert plan == "".join(f"(A{i} " for i in range(1, 60)) + "A60" + ")" * 59
""",
)

# ---------------------------------------------------------------------------------------
# 20. Li Chao tree: minimum of lines and segments
# ---------------------------------------------------------------------------------------
_ho(
    "ho_20_li_chao_convex_hull",
    "The lower-envelope index treats bounded segments as full lines and misses the best "
    "line at some query points. Repair src/core.py so that evaluate() satisfies "
    "docs/spec.md.",
    spec=r"""
# Lower envelope of lines and segments at integer points

`evaluate(lo, hi, ops)` (in `src/api.py`) maintains a set of linear functions over the
integer domain `lo <= x <= hi` and answers minimum queries. All numbers are integers.

## Operations (tuples, processed in order)
- `("line", m, b)`: add the function `f(x) = m * x + b`, valid on the whole domain.
- `("segment", m, b, left, right)`: add `f(x) = m * x + b`, valid only for integer
  `x` with `left <= x <= right`. The part of `[left, right]` outside the domain is
  ignored; if nothing is left (including `left > right`) the operation has no effect.
- `("query", x)`: report the minimum of `f(x)` over all functions added so far that
  are valid at `x`, or `None` when there is none.

## Output
The list of the query answers, in order. Answers are exact integers.

Example: `evaluate(0, 10, [("line", 0, 5), ("segment", 0, 1, 3, 6), ("query", 2),
("query", 3), ("query", 6), ("query", 7)])` returns `[5, 1, 1, 5]`.

## Errors
Raise `ValueError` when `lo > hi`, when a query point is outside `lo .. hi`, or when
an operation has an unknown name or a wrong number of fields.

## Limits
`-10**9 <= lo <= hi <= 10**9`, `|m|, |b| <= 10**9`, up to `10**5` operations.
The domain is far too large for an array indexed by `x`, and scanning all functions per
query is too slow: insertions and queries must take `O(log^2(hi - lo))` or better.
""",
    core=r"""
def _mid(lo, hi):
    return (lo + hi) // 2


def _new_node():
    # [slope, intercept, left child, right child]; slope None means "no line stored"
    return [None, None, None, None]


class LiChao:
    def __init__(self, lo, hi):
        if lo > hi:
            raise ValueError("empty domain")
        self.lo = lo
        self.hi = hi
        self.root = _new_node()

    def _insert(self, node, lo, hi, m, b):
        # the line is valid on the whole range [lo, hi] of this node
        while True:
            if node[0] is None:
                node[0], node[1] = m, b
                return
            mid = _mid(lo, hi)
            if m * mid + b < node[0] * mid + node[1]:
                node[0], m = m, node[0]
                node[1], b = b, node[1]
            if lo == hi:
                return
            if m * lo + b < node[0] * lo + node[1]:
                if node[2] is None:
                    node[2] = _new_node()
                node = node[2]
                hi = mid
            elif m * hi + b < node[0] * hi + node[1]:
                if node[3] is None:
                    node[3] = _new_node()
                node = node[3]
                lo = mid + 1
            else:
                return

    def _cover(self, node, lo, hi, m, b, left, right):
        if left <= lo and hi <= right:
            self._insert(node, lo, hi, m, b)
            return
        mid = _mid(lo, hi)
        if left <= mid:
            if node[2] is None:
                node[2] = _new_node()
            self._cover(node[2], lo, mid, m, b, left, right)
        if right > mid:
            if node[3] is None:
                node[3] = _new_node()
            self._cover(node[3], mid + 1, hi, m, b, left, right)

    def add_line(self, m, b):
        self._insert(self.root, self.lo, self.hi, m, b)

    def add_segment(self, m, b, left, right):
        left = max(left, self.lo)
        right = min(right, self.hi)
        if left > right:
            return
        self._cover(self.root, self.lo, self.hi, m, b, left, right)

    def query(self, x):
        if not self.lo <= x <= self.hi:
            raise ValueError("query point outside the domain")
        best = None
        node = self.root
        lo, hi = self.lo, self.hi
        while node is not None:
            if node[0] is not None:
                value = node[0] * x + node[1]
                if best is None or value < best:
                    best = value
            if lo == hi:
                break
            mid = _mid(lo, hi)
            if x <= mid:
                node = node[2]
                hi = mid
            else:
                node = node[3]
                lo = mid + 1
        return best


_ARITY = {"line": 3, "segment": 5, "query": 2}


def run(lo, hi, ops):
    tree = LiChao(lo, hi)
    answers = []
    for op in ops:
        if not op or op[0] not in _ARITY or len(op) != _ARITY[op[0]]:
            raise ValueError(f"malformed operation: {op!r}")
        if op[0] == "line":
            tree.add_line(op[1], op[2])
        elif op[0] == "segment":
            tree.add_segment(op[1], op[2], op[3], op[4])
        else:
            answers.append(tree.query(op[1]))
    return answers
""",
    bugs=(
        ("        if left <= lo and hi <= right:\n", "        if left <= hi and lo <= right:\n"),
        ("            if x <= mid:\n", "            if x < mid:\n"),
        ("        if not self.lo <= x <= self.hi:\n"
         "            raise ValueError(\"query point outside the domain\")\n", ""),
        ("            if m * mid + b < node[0] * mid + node[1]:\n"
         "                node[0], m = m, node[0]\n"
         "                node[1], b = b, node[1]\n"
         "            if lo == hi:\n"
         "                return\n",
         "            if lo == hi:\n"
         "                return\n"
         "            if m * mid + b < node[0] * mid + node[1]:\n"
         "                node[0], m = m, node[0]\n"
         "                node[1], b = b, node[1]\n"),
    ),
    api=r"""
from core import run


def evaluate(lo, hi, ops):
    return run(lo, hi, ops)
""",
    public=r"""
from api import evaluate


def test_full_lines():
    ops = [("query", 0), ("line", 2, 3), ("line", -1, 10), ("query", 0), ("query", 2),
           ("query", 3), ("query", 10)]
    assert evaluate(0, 10, ops) == [None, 3, 7, 7, 0]


def test_segment_only_counts_inside_its_range():
    ops = [("line", 0, 5), ("segment", 0, 1, 3, 6), ("query", 2), ("query", 3), ("query", 6),
           ("query", 7)]
    assert evaluate(0, 10, ops) == [5, 1, 1, 5]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _model(lo, hi, ops):
    active = []
    answers = []
    for op in ops:
        if op[0] == "line":
            active.append((op[1], op[2], lo, hi))
        elif op[0] == "segment":
            active.append((op[1], op[2], op[3], op[4]))
        else:
            x = op[1]
            values = [m * x + b for m, b, left, right in active if left <= x <= right]
            answers.append(min(values) if values else None)
    return answers


def _random_ops(rng, lo, hi, count, scale):
    ops = []
    marks = [lo, hi]
    for _ in range(count):
        roll = rng.random()
        if roll < 0.25:
            ops.append(("line", rng.randint(-scale, scale), rng.randint(-scale, scale)))
        elif roll < 0.55:
            left = rng.randint(lo - 3, hi + 3)
            right = rng.randint(lo - 3, hi + 3)
            if rng.random() < 0.8 and left > right:
                left, right = right, left
            marks += [x for x in (left - 1, left, right, right + 1) if lo <= x <= hi]
            ops.append(("segment", rng.randint(-scale, scale), rng.randint(-scale, scale), left, right))
        else:
            x = rng.choice(marks) if rng.random() < 0.5 else rng.randint(lo, hi)
            ops.append(("query", x))
    return ops


def test_edges():
    assert evaluate(5, 5, [("query", 5), ("line", 3, -1), ("query", 5), ("line", -3, 1), ("query", 5),
                           ("segment", 0, -99, 5, 5), ("query", 5)]) == [None, 14, -14, -99]
    assert evaluate(-1, 0, [("line", 1, 0), ("line", -1, 0), ("query", -1), ("query", 0),
                            ("line", 0, -1), ("query", -1), ("query", 0)]) == [-1, 0, -1, -1]
    ops = [("segment", 1, 0, -100, -8), ("segment", 1, 0, 8, 100), ("segment", 1, 0, 3, 2),
           ("query", -7), ("query", 7), ("segment", -2, 4, -7, -7), ("query", -7), ("query", -6),
           ("segment", 5, 5, -9, 9), ("query", -7), ("query", 7), ("query", 0)]
    assert evaluate(-7, 7, ops) == [None, None, 18, None, -30, 40, 5]
    ops = [("line", 1, 0), ("line", -1, 0), ("line", 0, -3), ("query", -4), ("query", -3), ("query", 0),
           ("query", 3), ("query", 4)]
    assert evaluate(-4, 4, ops) == [-4, -3, -3, -3, -4]
    big = 10**9
    ops = [("line", big, big), ("line", -big, -big), ("query", -big), ("query", big), ("query", 0),
           ("segment", 0, -3 * big * big, big, big), ("query", big), ("query", big - 1)]
    assert evaluate(-big, big, ops) == [big - big * big, -big * big - big, -big, -3 * big * big,
                                       -big * (big - 1) - big]
    for lo, hi, bad in ((0, 5, [("query", 6)]), (0, 5, [("query", -1)]), (3, 2, []), (0, 5, [("ray", 1, 2)]),
                        (0, 5, [("line", 1)]), (0, 5, [("segment", 1, 2, 3)]), (0, 5, [("query",)])):
        with pytest.raises(ValueError):
            evaluate(lo, hi, bad)


def test_invariants():
    rng = random.Random(20101)
    for _ in range(400):
        lo = rng.randint(-12, 6)
        hi = lo + rng.randint(0, 14)
        ops = _random_ops(rng, lo, hi, rng.randint(1, 30), rng.choice((2, 10)))
        assert evaluate(lo, hi, ops) == _model(lo, hi, ops), (lo, hi, ops)


def test_stress():
    rng = random.Random(20102)
    lo, hi = -10**9, 10**9
    ops = _random_ops(rng, lo, hi, 1500, 10**9)
    assert evaluate(lo, hi, ops) == _model(lo, hi, ops)
    # tangents of a parabola: the envelope at x is attained by the tangent nearest to x
    ops = [("line", -2 * t, t * t) for t in range(-300, 301, 3)]
    rng.shuffle(ops)
    ops += [("query", x) for x in range(-300, 301)]
    want = [min(-2 * t * x + t * t for t in (x - x % 3, x - x % 3 + 3) if -300 <= t <= 300)
            for x in range(-300, 301)]
    assert evaluate(-1000, 1000, ops) == want
""",
)

# ---------------------------------------------------------------------------------------
# 21. Strict two-phase locking with deadlock detection
# ---------------------------------------------------------------------------------------
_ho(
    "ho_21_2pl_deadlock_waitfor",
    "The lock manager lets readers overtake queued writers, never grants queued lock "
    "upgrades and aborts the wrong deadlock victim. Repair src/core.py so that "
    "evaluate() satisfies docs/spec.md.",
    spec=r"""
# Strict 2PL lock manager

`evaluate(ops)` (in `src/api.py`) replays a list of operations against a lock manager
and returns what happened. Transactions and resources are named by strings.

## Operations (tuples, processed in order)
- `("begin", txn)`: start a transaction. Its *age* is the position of its `begin`
  among all `begin` operations: a transaction that began later is *younger*.
- `("lock", txn, resource, mode)`: request a lock; `mode` is `"S"` (shared) or `"X"`
  (exclusive).
- `("commit", txn)`: finish successfully and release everything.
- `("abort", txn)`: finish unsuccessfully and release everything.

A transaction is `active`, `blocked` (it has exactly one pending lock request),
`committed` or `aborted`.

## State per resource
- *holders*: which transactions hold it and in which mode. Either any number of `S`
  holders or exactly one `X` holder.
- a FIFO *wait queue* of pending requests `(txn, mode)`.

Two modes *conflict* unless both are `S`.

## Lock requests (the transaction must be `active`)
1. The transaction already holds the resource in `X`, or in the same mode it asks
   for: nothing changes; record `("granted", txn, resource, mode)` with the requested
   mode.
2. Upgrade (it holds `S` and asks for `X`): if it is the only holder, its lock becomes
   `X` and `("granted", txn, resource, "X")` is recorded. Otherwise the request
   `(txn, "X")` is inserted at the **front** of the wait queue and the transaction
   blocks.
3. Otherwise (it holds nothing on the resource): the request is granted immediately
   only if the wait queue is empty **and** the mode does not conflict with any holder;
   record `("granted", txn, resource, mode)`. If not, the request is appended to the
   **back** of the queue and the transaction blocks.

Blocking records `("blocked", txn, resource, mode)`, then deadlock detection runs.

## Releasing (commit, abort and deadlock victims)
The transaction's pending request (if any) is removed from its queue and all its locks
are dropped. Then every resource it held or was queued on is processed, in ascending
resource-name order, with this loop: look at the request at the front of the queue;
- if the requester currently holds the resource (an upgrade), it can be granted only
  when it is the sole holder;
- otherwise it can be granted only when its mode conflicts with no holder.

If it can be granted: remove it from the queue, make it a holder in the requested mode,
the requester becomes `active`, record `("granted", txn, resource, mode)`, and look at
the new front. Stop at the first request that cannot be granted (strict FIFO) or when
the queue is empty.

## Deadlock detection
The wait-for graph has an edge `T -> U` (`T != U`) when `T` is blocked on a resource
with requested mode `M` and
- `U` holds that resource in a mode that conflicts with `M`, or
- `U` has a request **ahead of** `T` in that resource's queue whose mode conflicts
  with `M`.

Right after every `blocked` record: while the graph contains a cycle, take all
transactions that lie on at least one cycle, pick the **youngest** of them as victim,
record `("deadlock_abort", victim)`, mark it `aborted`, release it as described above
(which may record grants), and rebuild the graph.

## Commit / abort
`commit` requires an `active` transaction and records `("committed", txn)` before the
release. `abort` is allowed for `active` and `blocked` transactions and records
`("aborted", txn)` before the release.

## Output
A dict with exactly these keys:
- `"events"`: the list of recorded tuples, in order (`begin` records nothing);
- `"holders"`: `{resource: [(txn, mode), ...]}` sorted by transaction name, only for
  resources that have at least one holder;
- `"waiting"`: `{resource: [(txn, mode), ...]}` in queue order, only for non-empty
  queues;
- `"status"`: `{txn: "active" | "blocked" | "committed" | "aborted"}` for every
  transaction that ever began.

## Errors
Raise `ValueError` for: an unknown operation or wrong number of fields; `begin` of a
name that already began; `lock` or `commit` by a transaction that is not `active`
(never began, blocked, or finished); `abort` by a transaction that is neither `active`
nor `blocked`; a mode other than `"S"` / `"X"`.

## Example
`[("begin", "T1"), ("begin", "T2"), ("lock", "T1", "a", "X"), ("lock", "T2", "b", "X"),
("lock", "T1", "b", "X"), ("lock", "T2", "a", "X")]` produces the events
`granted T1 a X`, `granted T2 b X`, `blocked T1 b X`, `blocked T2 a X`,
`deadlock_abort T2`, `granted T1 b X`.
""",
    core=r"""
class LockManager:
    def __init__(self):
        self.birth = {}         # txn -> begin order
        self.status = {}        # txn -> active / blocked / committed / aborted
        self.holders = {}       # resource -> {txn: mode}
        self.queues = {}        # resource -> [(txn, mode), ...] in FIFO order
        self.waiting_on = {}    # blocked txn -> resource
        self.events = []

    # ---- helpers -----------------------------------------------------------------
    @staticmethod
    def _compatible(held, mode):
        return not held or (mode == "S" and all(m == "S" for m in held.values()))

    def _require(self, txn, allowed):
        if self.status.get(txn) not in allowed:
            raise ValueError(f"transaction {txn!r} cannot do that now")

    def _grant_waiters(self, resource):
        held = self.holders.setdefault(resource, {})
        queue = self.queues.setdefault(resource, [])
        while queue:
            txn, mode = queue[0]
            if txn in held:
                if len(held) != 1:
                    break
            elif not self._compatible(held, mode):
                break
            queue.pop(0)
            held[txn] = mode
            self.status[txn] = "active"
            del self.waiting_on[txn]
            self.events.append(("granted", txn, resource, mode))

    def _release(self, txn, final):
        touched = set()
        resource = self.waiting_on.pop(txn, None)
        if resource is not None:
            self.queues[resource] = [entry for entry in self.queues[resource] if entry[0] != txn]
            touched.add(resource)
        for name, held in self.holders.items():
            if txn in held:
                del held[txn]
                touched.add(name)
        self.status[txn] = final
        for name in sorted(touched):
            self._grant_waiters(name)

    def _wait_for(self):
        graph = {}
        for txn, resource in self.waiting_on.items():
            queue = self.queues[resource]
            index = next(i for i, entry in enumerate(queue) if entry[0] == txn)
            mode = queue[index][1]
            targets = set()
            for other, held_mode in self.holders[resource].items():
                if other != txn and (mode == "X" or held_mode == "X"):
                    targets.add(other)
            for other, wanted in queue[:index]:
                if mode == "X" or wanted == "X":
                    targets.add(other)
            graph[txn] = targets
        return graph

    @staticmethod
    def _on_cycle(graph, start):
        seen = set()
        stack = list(graph.get(start, ()))
        while stack:
            node = stack.pop()
            if node == start:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(graph.get(node, ()))
        return False

    def _resolve_deadlocks(self):
        while True:
            graph = self._wait_for()
            cyclic = [txn for txn in graph if self._on_cycle(graph, txn)]
            if not cyclic:
                return
            victim = max(cyclic, key=lambda txn: self.birth[txn])
            self.events.append(("deadlock_abort", victim))
            self._release(victim, "aborted")

    # ---- operations ----------------------------------------------------------------
    def begin(self, txn):
        if txn in self.status:
            raise ValueError(f"transaction {txn!r} already began")
        self.birth[txn] = len(self.birth)
        self.status[txn] = "active"

    def lock(self, txn, resource, mode):
        self._require(txn, ("active",))
        if mode not in ("S", "X"):
            raise ValueError(f"unknown lock mode {mode!r}")
        held = self.holders.setdefault(resource, {})
        queue = self.queues.setdefault(resource, [])
        current = held.get(txn)
        if current == "X" or current == mode:
            self.events.append(("granted", txn, resource, mode))
            return
        if current == "S":
            if len(held) == 1:
                held[txn] = "X"
                self.events.append(("granted", txn, resource, "X"))
                return
            queue.insert(0, (txn, "X"))
        else:
            if not queue and self._compatible(held, mode):
                held[txn] = mode
                self.events.append(("granted", txn, resource, mode))
                return
            queue.append((txn, mode))
        self.status[txn] = "blocked"
        self.waiting_on[txn] = resource
        self.events.append(("blocked", txn, resource, mode))
        self._resolve_deadlocks()

    def commit(self, txn):
        self._require(txn, ("active",))
        self.events.append(("committed", txn))
        self._release(txn, "committed")

    def abort(self, txn):
        self._require(txn, ("active", "blocked"))
        self.events.append(("aborted", txn))
        self._release(txn, "aborted")


_ARITY = {"begin": 2, "lock": 4, "commit": 2, "abort": 2}


def run(ops):
    manager = LockManager()
    for op in ops:
        if not op or op[0] not in _ARITY or len(op) != _ARITY[op[0]]:
            raise ValueError(f"malformed operation: {op!r}")
        getattr(manager, op[0])(*op[1:])
    return {
        "events": manager.events,
        "holders": {name: sorted(held.items()) for name, held in manager.holders.items() if held},
        "waiting": {name: list(queue) for name, queue in manager.queues.items() if queue},
        "status": dict(manager.status),
    }
""",
    bugs=(
        ("            if not queue and self._compatible(held, mode):\n",
         "            if self._compatible(held, mode):\n"),
        ("            victim = max(cyclic, key=lambda txn: self.birth[txn])\n",
         "            victim = max(cyclic)\n"),
        ("            if txn in held:\n"
         "                if len(held) != 1:\n"
         "                    break\n"
         "            elif not self._compatible(held, mode):\n"
         "                break\n",
         "            if not self._compatible(held, mode):\n"
         "                break\n"),
        ("            queue.insert(0, (txn, \"X\"))\n", "            queue.append((txn, \"X\"))\n"),
        ("            for other, wanted in queue[:index]:\n"
         "                if mode == \"X\" or wanted == \"X\":\n"
         "                    targets.add(other)\n", ""),
    ),
    api=r"""
from core import run


def evaluate(ops):
    return run(ops)
""",
    public=r"""
from api import evaluate


def test_fifo_queue_blocks_later_readers():
    ops = [("begin", "T1"), ("begin", "T2"), ("begin", "T3"),
           ("lock", "T1", "a", "S"), ("lock", "T2", "a", "X"), ("lock", "T3", "a", "S"),
           ("commit", "T1"), ("commit", "T2")]
    out = evaluate(ops)
    assert out["events"] == [
        ("granted", "T1", "a", "S"), ("blocked", "T2", "a", "X"), ("blocked", "T3", "a", "S"),
        ("committed", "T1"), ("granted", "T2", "a", "X"),
        ("committed", "T2"), ("granted", "T3", "a", "S")]
    assert out["holders"] == {"a": [("T3", "S")]}
    assert out["waiting"] == {}
    assert out["status"] == {"T1": "committed", "T2": "committed", "T3": "active"}


def test_deadlock_aborts_the_youngest():
    ops = [("begin", "T1"), ("begin", "T2"), ("lock", "T1", "a", "X"), ("lock", "T2", "b", "X"),
           ("lock", "T1", "b", "X"), ("lock", "T2", "a", "X")]
    out = evaluate(ops)
    assert out["events"] == [
        ("granted", "T1", "a", "X"), ("granted", "T2", "b", "X"), ("blocked", "T1", "b", "X"),
        ("blocked", "T2", "a", "X"), ("deadlock_abort", "T2"), ("granted", "T1", "b", "X")]
    assert out["status"] == {"T1": "active", "T2": "aborted"}


def test_sole_holder_upgrades_in_place():
    out = evaluate([("begin", "T1"), ("lock", "T1", "a", "S"), ("lock", "T1", "a", "X")])
    assert out["events"] == [("granted", "T1", "a", "S"), ("granted", "T1", "a", "X")]
    assert out["holders"] == {"a": [("T1", "X")]}
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _begin(*names):
    return [("begin", name) for name in names]


def test_edges():
    assert evaluate([]) == {"events": [], "holders": {}, "waiting": {}, "status": {}}
    # victim is chosen by age, not by name: "a" began last
    ops = _begin("b", "a") + [("lock", "b", "x", "X"), ("lock", "a", "y", "X"),
                              ("lock", "b", "y", "X"), ("lock", "a", "x", "X")]
    out = evaluate(ops)
    assert out["events"][-2:] == [("deadlock_abort", "a"), ("granted", "b", "y", "X")]
    assert out["status"] == {"b": "active", "a": "aborted"}
    assert out["holders"] == {"x": [("b", "X")], "y": [("b", "X")]} and out["waiting"] == {}
    # two readers both asking for an upgrade
    ops = _begin("A", "B") + [("lock", "A", "r", "S"), ("lock", "B", "r", "S"),
                              ("lock", "A", "r", "X"), ("lock", "B", "r", "X")]
    out = evaluate(ops)
    assert out["events"] == [
        ("granted", "A", "r", "S"), ("granted", "B", "r", "S"), ("blocked", "A", "r", "X"),
        ("blocked", "B", "r", "X"), ("deadlock_abort", "B"), ("granted", "A", "r", "X")]
    assert out["holders"] == {"r": [("A", "X")]}
    # a queued upgrade is served when the other reader leaves, ahead of older waiters
    ops = _begin("A", "B", "C") + [("lock", "A", "r", "S"), ("lock", "B", "r", "S"),
                                   ("lock", "C", "r", "X"), ("lock", "A", "r", "X"), ("commit", "B")]
    out = evaluate(ops)
    assert out["events"] == [
        ("granted", "A", "r", "S"), ("granted", "B", "r", "S"), ("blocked", "C", "r", "X"),
        ("blocked", "A", "r", "X"), ("committed", "B"), ("granted", "A", "r", "X")]
    assert out["waiting"] == {"r": [("C", "X")]}
    assert out["status"] == {"A": "active", "B": "committed", "C": "blocked"}
    # re-requesting a covered mode changes nothing
    ops = _begin("A") + [("lock", "A", "r", "X"), ("lock", "A", "r", "S"), ("lock", "A", "r", "X")]
    out = evaluate(ops)
    assert out["events"] == [("granted", "A", "r", "X"), ("granted", "A", "r", "S"), ("granted", "A", "r", "X")]
    assert out["holders"] == {"r": [("A", "X")]}


def test_queues_and_cycles():
    # three-way cycle; the youngest (t3) is not the transaction that closed the cycle
    ops = _begin("t1", "t2", "t3") + [
        ("lock", "t1", "a", "X"), ("lock", "t2", "b", "X"), ("lock", "t3", "c", "X"),
        ("lock", "t3", "a", "X"), ("lock", "t2", "c", "X"), ("lock", "t1", "b", "X")]
    out = evaluate(ops)
    assert out["events"][3:] == [
        ("blocked", "t3", "a", "X"), ("blocked", "t2", "c", "X"), ("blocked", "t1", "b", "X"),
        ("deadlock_abort", "t3"), ("granted", "t2", "c", "X")]
    assert out["holders"] == {"a": [("t1", "X")], "b": [("t2", "X")], "c": [("t2", "X")]}
    assert out["waiting"] == {"b": [("t1", "X")]}
    assert out["status"] == {"t1": "blocked", "t2": "active", "t3": "aborted"}
    # a blocked writer aborts; both readers behind it are granted together later
    ops = _begin("w", "r1", "r2", "x2") + [
        ("lock", "w", "k", "X"), ("lock", "r1", "k", "S"), ("lock", "x2", "k", "X"),
        ("lock", "r2", "k", "S"), ("abort", "x2"), ("commit", "w")]
    out = evaluate(ops)
    assert out["events"] == [
        ("granted", "w", "k", "X"), ("blocked", "r1", "k", "S"), ("blocked", "x2", "k", "X"),
        ("blocked", "r2", "k", "S"), ("aborted", "x2"), ("committed", "w"),
        ("granted", "r1", "k", "S"), ("granted", "r2", "k", "S")]
    assert out["holders"] == {"k": [("r1", "S"), ("r2", "S")]}
    # a deadlock that only exists through the queue order (reader behind a queued writer)
    ops = _begin("h", "w", "r") + [
        ("lock", "h", "p", "S"), ("lock", "r", "q", "X"), ("lock", "w", "p", "X"),
        ("lock", "r", "p", "S"), ("lock", "h", "q", "S")]
    out = evaluate(ops)
    assert out["events"] == [
        ("granted", "h", "p", "S"), ("granted", "r", "q", "X"), ("blocked", "w", "p", "X"),
        ("blocked", "r", "p", "S"), ("blocked", "h", "q", "S"), ("deadlock_abort", "r"),
        ("granted", "h", "q", "S")]
    assert out["waiting"] == {"p": [("w", "X")]}
    assert out["status"] == {"h": "active", "w": "blocked", "r": "aborted"}
    # releases are processed in resource-name order
    ops = _begin("o", "m", "n") + [
        ("lock", "o", "z", "X"), ("lock", "o", "y", "X"), ("lock", "m", "z", "S"),
        ("lock", "n", "y", "S"), ("commit", "o")]
    assert evaluate(ops)["events"][-3:] == [
        ("committed", "o"), ("granted", "n", "y", "S"), ("granted", "m", "z", "S")]


def test_errors():
    base = _begin("A", "B") + [("lock", "A", "r", "X"), ("lock", "B", "r", "S")]
    for extra in ([("begin", "A")], [("lock", "B", "q", "S")], [("commit", "B")], [("lock", "C", "r", "S")],
                  [("commit", "C")], [("abort", "C")], [("lock", "A", "r", "U")], [("commit", "A"), ("commit", "A")],
                  [("commit", "A"), ("lock", "A", "r", "S")], [("abort", "A"), ("abort", "A")],
                  [("unlock", "A", "r")], [("lock", "A", "r")], [("begin",)], [("abort", "B"), ("begin", "B")]):
        with pytest.raises(ValueError):
            evaluate(base + extra)
    assert evaluate(base + [("abort", "B")])["status"] == {"A": "active", "B": "aborted"}


def _wait_for(out):
    graph = {}
    for resource, queue in out["waiting"].items():
        held = dict(out["holders"].get(resource, []))
        for index, (txn, mode) in enumerate(queue):
            targets = {other for other, m in held.items() if other != txn and "X" in (mode, m)}
            targets |= {other for other, m in queue[:index] if "X" in (mode, m)}
            graph[txn] = targets
    return graph


def _check_state(out):
    status = out["status"]
    queued = [txn for queue in out["waiting"].values() for txn, _ in queue]
    assert sorted(queued) == sorted(t for t, s in status.items() if s == "blocked")
    for resource, held in out["holders"].items():
        modes = [mode for _, mode in held]
        assert held == sorted(held) and held
        assert modes.count("X") == 0 or len(modes) == 1
        assert all(status[txn] in ("active", "blocked") for txn, _ in held)
    for resource, queue in out["waiting"].items():
        held = dict(out["holders"].get(resource, []))
        txn, mode = queue[0]
        if txn in held:
            assert len(held) > 1
        else:
            assert held and ("X" in held.values() or mode == "X")
    graph = _wait_for(out)
    assert all(targets for targets in graph.values())
    while graph:
        free = [txn for txn, targets in graph.items() if not (targets & set(graph))]
        assert free, "wait-for graph still has a cycle"
        for txn in free:
            del graph[txn]


def test_invariants():
    rng = random.Random(21101)
    aborted_by_detector = 0
    for _ in range(60):
        names = [f"t{i}" for i in rng.sample(range(10), 5)]
        ops = []
        previous = evaluate(ops)
        for _ in range(30):
            status = previous["status"]
            active = sorted(t for t, s in status.items() if s == "active")
            blocked = sorted(t for t, s in status.items() if s == "blocked")
            fresh = [name for name in names if name not in status]
            roll = rng.random()
            if fresh and (roll < 0.15 or not active):
                op = ("begin", rng.choice(fresh))
            elif active and roll < 0.85:
                op = ("lock", rng.choice(active), rng.choice("abc"), rng.choice("SSX"))
            elif active and roll < 0.93:
                op = ("commit", rng.choice(active))
            elif active or blocked:
                op = ("abort", rng.choice(active + blocked))
            else:
                break
            ops.append(op)
            out = evaluate(ops)
            assert out["events"][:len(previous["events"])] == previous["events"]
            _check_state(out)
            previous = out
        aborted_by_detector += sum(1 for event in previous["events"] if event[0] == "deadlock_abort")
        assert evaluate(list(ops)) == previous
    assert aborted_by_detector > 5
""",
)

# ---------------------------------------------------------------------------------------
# 22. Deterministic Raft leader election
# ---------------------------------------------------------------------------------------
_ho(
    "ho_22_raft_leader_election",
    "The election simulator elects candidates with stale logs, loses votes across term "
    "changes and miscounts majorities. Repair src/core.py so that evaluate() satisfies "
    "docs/spec.md.",
    spec=r"""
# Deterministic Raft leader election

`evaluate(nodes, events)` (in `src/api.py`) simulates leader election in a cluster. All
message exchanges happen synchronously inside the event that triggers them, so the run
is fully deterministic.

## Input
- `nodes`: dict mapping a node name (`str`) to `(term, log)`: its current term (`int`)
  and its log, a list with the term of every entry (e.g. `[1, 1, 2]`). Every node
  starts as a `follower` that has not voted (`voted_for = None`). Inputs must not be
  mutated.
- `events`: list of tuples, processed in order.

Each node has: `role` (`"follower"`, `"candidate"`, `"leader"` or `"down"`), `term`,
`voted_for` (a node name or `None`) and `log`. `term`, `voted_for` and `log` are
persistent: they survive `down` / `up`.

The *log position* of a node is the pair `(term of its last entry, number of entries)`,
or `(0, 0)` for an empty log. Positions are compared as Python tuples.

Two different nodes can exchange messages when neither is `down` and the link between
them is not cut. "Peers in order" always means the other nodes in ascending name order,
skipping those the sender cannot exchange messages with.

A candidate has a *majority* when the number of votes it holds (its own included) is
strictly greater than half of **all** nodes of the cluster (down nodes count in the
total).

## Events
- `("timeout", n)`: ignored if `n` is `down` or `leader`. Otherwise `n` starts an
  election: `term += 1`, `role = "candidate"`, `voted_for = n`, and its vote set becomes
  `{n}`. If that is already a majority it becomes leader (see below). Otherwise it
  sends a vote request to its peers in order, one at a time; after each exchange, if
  `n` is no longer a candidate (it won or stepped down) it stops sending.

  **Vote request from candidate `c` (term `T` = c's current term) to peer `p`:**
  1. if `T > p.term`: `p.term = T`, `p.role = "follower"`, `p.voted_for = None`;
  2. `p` grants the vote iff `T == p.term` and `p.voted_for` is `None` or `c` and
     `c`'s log position `>=` `p`'s log position; when granting, `p.voted_for = c`;
  3. the reply carries `p.term` and the decision: if `p.term > c.term` then
     `c.term = p.term`, `c.role = "follower"`, `c.voted_for = None`; otherwise, if the
     vote was granted, `p` joins `c`'s vote set and, when that is a majority, `c`
     becomes leader.

  **Becoming leader:** `role = "leader"`, the pair `(name, term)` is appended to the
  result list `elected`, and the new leader immediately sends a heartbeat round.

- `("heartbeat", n)`: ignored unless `n` is `leader`; otherwise a heartbeat round.

  **Heartbeat round of leader `l`:** for each peer `p` in order:
  if `l.term >= p.term`: when `l.term > p.term` set `p.term = l.term` and
  `p.voted_for = None`; in both cases `p.role = "follower"`.
  Otherwise (`p.term > l.term`): `l.term = p.term`, `l.role = "follower"`,
  `l.voted_for = None`, and the round stops immediately.

- `("append", n, count)`: ignored unless `n` is `leader`; otherwise `count` (`>= 0`)
  entries with the leader's current term are appended to its own log (no replication
  is simulated).
- `("down", n)`: `n.role = "down"` (nothing else changes). `("up", n)`: if `n` is
  `down` it becomes a `follower` (nothing else changes); otherwise ignored.
- `("cut", a, b)` / `("heal", a, b)`: cut / restore the (symmetric) link between two
  different nodes. Cutting a cut link or healing an intact link changes nothing.

## Output
`{"nodes": {name: {"role": ..., "term": ..., "voted_for": ..., "log": [...]}},
"elected": [(name, term), ...]}` covering every node.

## Errors
Raise `ValueError` for an unknown event name, a wrong number of fields, an unknown node
name, `cut` / `heal` with `a == b`, or a negative `count`.
""",
    core=r"""
class _Node:
    __slots__ = ("role", "term", "voted_for", "log", "votes")

    def __init__(self, term, log):
        self.role = "follower"
        self.term = term
        self.voted_for = None
        self.log = list(log)
        self.votes = set()

    def position(self):
        return (self.log[-1], len(self.log)) if self.log else (0, 0)


class Cluster:
    def __init__(self, nodes):
        self.nodes = {name: _Node(*nodes[name]) for name in sorted(nodes)}
        self.cut_links = set()
        self.elected = []

    # ---- plumbing ------------------------------------------------------------------
    def _node(self, name):
        if name not in self.nodes:
            raise ValueError(f"unknown node {name!r}")
        return self.nodes[name]

    def _peers(self, name):
        for other in self.nodes:
            if other == name or frozenset((name, other)) in self.cut_links:
                continue
            if self.nodes[other].role == "down" or self.nodes[name].role == "down":
                continue
            yield other

    def _has_majority(self, node):
        return 2 * len(node.votes) > len(self.nodes)

    # ---- protocol ------------------------------------------------------------------
    def _request_vote(self, candidate_name, peer_name):
        candidate = self.nodes[candidate_name]
        peer = self.nodes[peer_name]
        term = candidate.term
        if term > peer.term:
            peer.term = term
            peer.role = "follower"
            peer.voted_for = None
        granted = (term == peer.term
                   and peer.voted_for in (None, candidate_name)
                   and candidate.position() >= peer.position())
        if granted:
            peer.voted_for = candidate_name
        if peer.term > candidate.term:
            candidate.term = peer.term
            candidate.role = "follower"
            candidate.voted_for = None
        elif granted:
            candidate.votes.add(peer_name)
            if self._has_majority(candidate):
                self._become_leader(candidate_name)

    def _become_leader(self, name):
        leader = self.nodes[name]
        leader.role = "leader"
        self.elected.append((name, leader.term))
        self._heartbeat_round(name)

    def _heartbeat_round(self, name):
        leader = self.nodes[name]
        for other in list(self._peers(name)):
            follower = self.nodes[other]
            if leader.term >= follower.term:
                if leader.term > follower.term:
                    follower.term = leader.term
                    follower.voted_for = None
                follower.role = "follower"
            else:
                leader.term = follower.term
                leader.role = "follower"
                leader.voted_for = None
                return

    # ---- events --------------------------------------------------------------------
    def timeout(self, name):
        node = self._node(name)
        if node.role in ("down", "leader"):
            return
        node.term += 1
        node.role = "candidate"
        node.voted_for = name
        node.votes = {name}
        if self._has_majority(node):
            self._become_leader(name)
            return
        for other in list(self._peers(name)):
            self._request_vote(name, other)
            if node.role != "candidate":
                break

    def heartbeat(self, name):
        if self._node(name).role == "leader":
            self._heartbeat_round(name)

    def append(self, name, count):
        node = self._node(name)
        if count < 0:
            raise ValueError("negative entry count")
        if node.role == "leader":
            node.log.extend([node.term] * count)

    def down(self, name):
        self._node(name).role = "down"

    def up(self, name):
        node = self._node(name)
        if node.role == "down":
            node.role = "follower"

    def cut(self, a, b):
        self._link(a, b)
        self.cut_links.add(frozenset((a, b)))

    def heal(self, a, b):
        self._link(a, b)
        self.cut_links.discard(frozenset((a, b)))

    def _link(self, a, b):
        self._node(a)
        self._node(b)
        if a == b:
            raise ValueError("a link needs two different nodes")


_ARITY = {"timeout": 2, "heartbeat": 2, "append": 3, "down": 2, "up": 2, "cut": 3, "heal": 3}


def run(nodes, events):
    cluster = Cluster(nodes)
    for event in events:
        if not event or event[0] not in _ARITY or len(event) != _ARITY[event[0]]:
            raise ValueError(f"malformed event: {event!r}")
        getattr(cluster, event[0])(*event[1:])
    return {
        "nodes": {name: {"role": node.role, "term": node.term, "voted_for": node.voted_for,
                         "log": list(node.log)}
                  for name, node in cluster.nodes.items()},
        "elected": cluster.elected,
    }
""",
    bugs=(
        ("                   and candidate.position() >= peer.position())\n",
         "                   and len(candidate.log) >= len(peer.log))\n"),
        ("            peer.term = term\n            peer.role = \"follower\"\n            peer.voted_for = None\n",
         "            peer.term = term\n            peer.role = \"follower\"\n"),
        ("        return 2 * len(node.votes) > len(self.nodes)\n",
         "        alive = sum(1 for other in self.nodes.values() if other.role != \"down\")\n"
         "        return 2 * len(node.votes) > alive\n"),
        ("        if node.role == \"down\":\n            node.role = \"follower\"\n",
         "        if node.role == \"down\":\n            node.role = \"follower\"\n            node.voted_for = None\n"),
        ("        if node.role in (\"down\", \"leader\"):\n", "        if node.role == \"down\":\n"),
        ("                leader.term = follower.term\n"
         "                leader.role = \"follower\"\n"
         "                leader.voted_for = None\n"
         "                return\n",
         "                leader.term = follower.term\n"
         "                leader.role = \"follower\"\n"
         "                leader.voted_for = None\n"),
    ),
    api=r"""
from core import run


def evaluate(nodes, events):
    return run(nodes, events)
""",
    public=r"""
from api import evaluate


def _node(role, term, voted_for, log=()):
    return {"role": role, "term": term, "voted_for": voted_for, "log": list(log)}


def test_simple_election():
    out = evaluate({"a": (0, []), "b": (0, []), "c": (0, [])}, [("timeout", "a")])
    assert out["elected"] == [("a", 1)]
    assert out["nodes"] == {"a": _node("leader", 1, "a"), "b": _node("follower", 1, "a"),
                            "c": _node("follower", 1, None)}


def test_stale_log_cannot_win():
    nodes = {"a": (2, [1, 1, 1]), "b": (2, [1, 2]), "c": (2, [1, 2])}
    out = evaluate(nodes, [("timeout", "a")])
    assert out["elected"] == [] and out["nodes"]["a"] == _node("candidate", 3, "a", [1, 1, 1])
    out = evaluate(nodes, [("timeout", "a"), ("timeout", "b")])
    assert out["elected"] == [("b", 4)]
    assert out["nodes"] == {"a": _node("follower", 4, "b", [1, 1, 1]), "b": _node("leader", 4, "b", [1, 2]),
                            "c": _node("follower", 4, None, [1, 2])}


def test_split_vote_then_new_term():
    nodes = {name: (0, []) for name in "abcd"}
    events = [("cut", "a", "c"), ("cut", "a", "d"), ("timeout", "a"), ("heal", "a", "c"),
              ("heal", "a", "d"), ("timeout", "c"), ("timeout", "a")]
    out = evaluate(nodes, events)
    assert out["elected"] == [("a", 2)]
    assert out["nodes"] == {"a": _node("leader", 2, "a"), "b": _node("follower", 2, "a"),
                            "c": _node("follower", 2, "a"), "d": _node("follower", 2, None)}
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _node(role, term, voted_for, log=()):
    return {"role": role, "term": term, "voted_for": voted_for, "log": list(log)}


def _fresh(names, term=0):
    return {name: (term, []) for name in names}


def test_edges():
    assert evaluate({}, []) == {"nodes": {}, "elected": []}
    assert evaluate({"solo": (3, [1])}, [("timeout", "solo"), ("timeout", "solo"), ("append", "solo", 2)]) == {
        "nodes": {"solo": _node("leader", 4, "solo", [1, 4, 4])}, "elected": [("solo", 4)]}
    # the winner stops asking for votes, then its heartbeat meets a higher term
    nodes = _fresh("abcd")
    nodes["e"] = (5, [])
    out = evaluate(nodes, [("timeout", "a")])
    assert out["elected"] == [("a", 1)]
    assert out["nodes"] == {"a": _node("follower", 5, None), "b": _node("follower", 1, "a"),
                            "c": _node("follower", 1, "a"), "d": _node("follower", 1, None),
                            "e": _node("follower", 5, None)}
    # ... and the heartbeat round stops right there: "e" never hears from the deposed leader
    nodes = _fresh("abce")
    nodes["d"] = (9, [])
    out = evaluate(nodes, [("timeout", "c")])
    assert out["elected"] == [("c", 1)]
    assert out["nodes"] == {"a": _node("follower", 1, "c"), "b": _node("follower", 1, "c"),
                            "c": _node("follower", 9, None), "d": _node("follower", 9, None),
                            "e": _node("follower", 0, None)}
    # a vote reply with a higher term makes the candidate step down at once
    out = evaluate({"a": (0, []), "b": (7, []), "c": (0, [])}, [("timeout", "a")])
    assert out == {"nodes": {"a": _node("follower", 7, None), "b": _node("follower", 7, None),
                             "c": _node("follower", 0, None)}, "elected": []}
    # down nodes still count in the cluster size
    out = evaluate(_fresh("abc"), [("down", "b"), ("down", "c"), ("timeout", "a")])
    assert out["elected"] == [] and out["nodes"]["a"] == _node("candidate", 1, "a")
    out = evaluate(_fresh("abc"), [("down", "b"), ("down", "c"), ("timeout", "a"), ("up", "b"),
                                   ("up", "a"), ("timeout", "a")])
    assert out["elected"] == [("a", 2)]
    assert out["nodes"] == {"a": _node("leader", 2, "a"), "b": _node("follower", 2, "a"),
                            "c": _node("down", 0, None)}
    nodes = {"a": (1, [1]), "b": (1, [1])}
    events = [("timeout", "a")]
    evaluate(nodes, events)
    assert nodes == {"a": (1, [1]), "b": (1, [1])} and events == [("timeout", "a")]


def test_votes_and_logs():
    # a vote survives a restart
    events = [("cut", "a", "c"), ("cut", "a", "d"), ("cut", "a", "e"), ("timeout", "a"),
              ("down", "b"), ("up", "b"), ("timeout", "c")]
    out = evaluate(_fresh("abcde"), events)
    assert out["elected"] == [("c", 1)]
    assert out["nodes"] == {"a": _node("candidate", 1, "a"), "b": _node("follower", 1, "a"),
                            "c": _node("leader", 1, "c"), "d": _node("follower", 1, "c"),
                            "e": _node("follower", 1, "c")}
    # timeouts on a leader are ignored; a longer log blocks the vote but not the election
    events = [("timeout", "a"), ("append", "a", 2), ("timeout", "a"), ("append", "b", 5), ("timeout", "b")]
    out = evaluate(_fresh("abc"), events)
    assert out["elected"] == [("a", 1), ("b", 2)]
    assert out["nodes"] == {"a": _node("follower", 2, None, [1, 1]), "b": _node("leader", 2, "b"),
                            "c": _node("follower", 2, "b")}
    # log position compares the last term first, then the length
    nodes = {"a": (3, [1, 1, 1, 1]), "b": (3, [1, 3]), "c": (3, [1, 3, 3]), "d": (3, [2, 2, 2]), "e": (3, [])}
    out = evaluate(nodes, [("timeout", "b")])
    assert out["elected"] == [("b", 4)]
    assert [out["nodes"][n]["voted_for"] for n in "abcde"] == ["b", "b", None, "b", None]
    out = evaluate(nodes, [("timeout", "a")])
    assert out["elected"] == [] and out["nodes"]["a"]["role"] == "candidate"
    assert [out["nodes"][n]["voted_for"] for n in "abcde"] == ["a", None, None, None, "a"]
    out = evaluate(nodes, [("timeout", "d")])
    assert out["elected"] == [("d", 4)] and out["nodes"]["d"]["role"] == "leader"
    assert [out["nodes"][n]["voted_for"] for n in "abcde"] == ["d", None, None, "d", "d"]
    out = evaluate(nodes, [("timeout", "d"), ("timeout", "c")])
    assert out["elected"] == [("d", 4), ("c", 5)] and out["nodes"]["d"] == _node("follower", 5, None, [2, 2, 2])
    assert [out["nodes"][n]["voted_for"] for n in "abcde"] == ["c", "c", "c", None, None]


def test_partitions_and_heartbeats():
    events = [("timeout", "a"), ("cut", "a", "b"), ("cut", "c", "a"), ("timeout", "b")]
    out = evaluate(_fresh("abc"), events)
    assert out["elected"] == [("a", 1), ("b", 2)]
    assert out["nodes"] == {"a": _node("leader", 1, "a"), "b": _node("leader", 2, "b"),
                            "c": _node("follower", 2, "b")}
    out = evaluate(_fresh("abc"), events + [("heartbeat", "c"), ("heal", "b", "a"), ("heartbeat", "a")])
    assert out["nodes"] == {"a": _node("follower", 2, None), "b": _node("leader", 2, "b"),
                            "c": _node("follower", 2, "b")}
    out = evaluate(_fresh("abc"), events + [("heal", "b", "a"), ("heartbeat", "b"), ("heartbeat", "a")])
    assert out["nodes"]["a"] == _node("follower", 2, None) and out["elected"] == [("a", 1), ("b", 2)]
    # a heartbeat turns a same-term candidate back into a follower but keeps its vote
    events = [("cut", "a", "c"), ("timeout", "c"), ("timeout", "a"), ("heal", "c", "a")]
    out = evaluate(_fresh("abc"), events + [("heartbeat", "a")])
    assert out["elected"] == [("c", 1)]
    assert out["nodes"] == {"a": _node("candidate", 1, "a"), "b": _node("follower", 1, "c"),
                            "c": _node("leader", 1, "c")}
    out = evaluate(_fresh("abc"), events + [("heartbeat", "c")])
    assert out["elected"] == [("c", 1)]
    assert out["nodes"] == {"a": _node("follower", 1, "a"), "b": _node("follower", 1, "c"),
                            "c": _node("leader", 1, "c")}


def test_errors():
    nodes = _fresh("ab")
    for bad in ([("timeout", "z")], [("elect", "a")], [("timeout",)], [("cut", "a", "a")], [("heal", "b", "b")],
                [("cut", "a", "z")], [("append", "a", -1)], [("append", "a")], [("down", "q")], [("up", "q")],
                [("heartbeat", "q")], [("timeout", "a"), ("cut", "a")]):
        with pytest.raises(ValueError):
            evaluate(nodes, bad)
    assert evaluate(nodes, [("append", "a", 3), ("heartbeat", "a"), ("up", "a"), ("heal", "a", "b")]) == {
        "nodes": {"a": _node("follower", 0, None), "b": _node("follower", 0, None)}, "elected": []}


def test_invariants():
    rng = random.Random(22101)
    elections = 0
    for _ in range(80):
        names = list("abcde")[:rng.choice((3, 4, 5))]
        nodes = {}
        for name in names:
            log = sorted(rng.randint(1, 3) for _ in range(rng.randint(0, 3)))
            nodes[name] = (max(log, default=0) + rng.randint(0, 1), log)
        events = []
        previous = evaluate(nodes, events)
        for _ in range(25):
            roll = rng.random()
            a, b = rng.sample(names, 2)
            if roll < 0.45:
                events.append(("timeout", a))
            elif roll < 0.55:
                events.append(("heartbeat", a))
            elif roll < 0.65:
                events.append(("append", a, rng.randint(0, 2)))
            elif roll < 0.75:
                events.append((rng.choice(("down", "up")), a))
            else:
                events.append((rng.choice(("cut", "heal")), a, b))
            out = evaluate(nodes, events)
            assert out["elected"][:len(previous["elected"])] == previous["elected"]
            terms = [term for _, term in out["elected"]]
            assert len(set(terms)) == len(terms), "two leaders elected in one term"
            leaders = {}
            for name, node in out["nodes"].items():
                assert node["term"] >= previous["nodes"][name]["term"]
                assert node["log"][:len(previous["nodes"][name]["log"])] == previous["nodes"][name]["log"]
                if node["role"] in ("leader", "candidate"):
                    assert node["voted_for"] == name
                if node["role"] == "leader":
                    assert (name, node["term"]) in out["elected"]
                    assert leaders.setdefault(node["term"], name) == name
                if node["term"] == previous["nodes"][name]["term"] and previous["nodes"][name]["voted_for"]:
                    assert node["voted_for"] == previous["nodes"][name]["voted_for"]
            for name, term in out["elected"][len(previous["elected"]):]:
                voters = [n for n, node in out["nodes"].items() if node["term"] == term and node["voted_for"] == name]
                stale = [n for n, node in out["nodes"].items() if node["term"] > term]
                assert 2 * (len(voters) + len(stale)) > len(names)
            previous = out
        elections += len(previous["elected"])
    assert elections > 40
""",
)

# ---------------------------------------------------------------------------------------
# 23. Causal broadcast with vector clocks
# ---------------------------------------------------------------------------------------
_ho(
    "ho_23_vector_clock_causal",
    "The causal broadcast layer delivers messages before their causes, stalls after the "
    "first buffered delivery and misreports concurrency. Repair src/core.py so that "
    "evaluate() satisfies docs/spec.md.",
    spec=r"""
# Causal broadcast delivery

`evaluate(processes, events)` (in `src/api.py`) simulates causally ordered broadcast.

## Model
- `processes`: list of distinct process names (`str`).
- Every process `p` keeps a vector clock `V_p`: a dict with one integer per process,
  initially all `0`. `V_p[k]` is the number of messages broadcast by `k` that `p` has
  delivered so far.
- Every process keeps the list of message ids it has delivered (in delivery order) and
  a buffer of received but not yet deliverable messages.

## Events (tuples, processed in order)
- `("send", p, msg)`: `p` broadcasts a new message with the unique id `msg`.
  `V_p[p] += 1`; the message's timestamp is a copy of `V_p` taken right after that
  increment; `p` delivers its own message immediately (it is appended to `p`'s
  delivered list).
- `("recv", q, msg)`: the message arrives at `q`. If `q` already delivered or buffered
  it (this includes `q` being its sender) nothing happens. Otherwise it is put into
  `q`'s buffer and the delivery loop of `q` runs.
- `("relation", m1, m2)`: appends one string to the result list `relations`:
  `"equal"` if `m1 == m2`; otherwise `"before"` if the timestamp of `m1` is
  component-wise `<=` the timestamp of `m2`, `"after"` if it is component-wise `>=`,
  and `"concurrent"` if neither holds.

## Delivery loop of `q`
A buffered message with sender `s` and timestamp `T` is *deliverable* when
`T[s] == V_q[s] + 1` and `T[k] <= V_q[k]` for every other process `k`.
Repeat: among the deliverable buffered messages pick the one whose **sender name is
smallest**; deliver it (append its id to `q`'s delivered list, set `V_q[s] = T[s]`,
remove it from the buffer). Stop when no buffered message is deliverable.

## Output
A dict with exactly these keys:
- `"delivered"`: `{process: [message ids in delivery order]}`;
- `"buffered"`: `{process: sorted list of buffered message ids}`;
- `"clocks"`: `{process: {process: int}}`, the final vector clocks;
- `"relations"`: the answers of the `relation` events, in order.

All processes appear in the first three dicts.

## Errors
Raise `ValueError` for: duplicate names in `processes`; an unknown event name or wrong
number of fields; an unknown process; `send` with an id that was already sent; `recv`
or `relation` naming an id that has not been sent yet.
""",
    core=r"""
def run(processes, events):
    names = list(processes)
    if len(set(names)) != len(names):
        raise ValueError("duplicate process name")
    clock = {p: {k: 0 for k in names} for p in names}
    delivered = {p: [] for p in names}
    buffered = {p: [] for p in names}
    known = {p: set() for p in names}     # delivered or buffered message ids
    messages = {}                         # id -> (sender, timestamp)
    relations = []

    def deliverable(q, msg):
        sender, stamp = messages[msg]
        mine = clock[q]
        return stamp[sender] == mine[sender] + 1 and all(
            stamp[k] <= mine[k] for k in names if k != sender)

    def drain(q):
        while True:
            ready = [msg for msg in buffered[q] if deliverable(q, msg)]
            if not ready:
                return
            msg = min(ready, key=lambda item: messages[item][0])
            sender, stamp = messages[msg]
            clock[q][sender] = stamp[sender]
            delivered[q].append(msg)
            buffered[q].remove(msg)

    def lookup(msg):
        if msg not in messages:
            raise ValueError(f"unknown message {msg!r}")
        return messages[msg]

    for event in events:
        kind = event[0] if event else None
        if kind in ("send", "recv", "relation") and len(event) != 3:
            raise ValueError(f"malformed event: {event!r}")
        if kind == "send":
            _, p, msg = event
            if p not in clock:
                raise ValueError(f"unknown process {p!r}")
            if msg in messages:
                raise ValueError(f"message {msg!r} was already sent")
            clock[p][p] += 1
            messages[msg] = (p, dict(clock[p]))
            delivered[p].append(msg)
            known[p].add(msg)
        elif kind == "recv":
            _, q, msg = event
            if q not in clock:
                raise ValueError(f"unknown process {q!r}")
            lookup(msg)
            if msg in known[q]:
                continue
            known[q].add(msg)
            buffered[q].append(msg)
            drain(q)
        elif kind == "relation":
            _, first, second = event
            a = lookup(first)[1]
            b = lookup(second)[1]
            if first == second:
                relations.append("equal")
                continue
            before = all(a[k] <= b[k] for k in names)
            after = all(a[k] >= b[k] for k in names)
            relations.append("before" if before else "after" if after else "concurrent")
        else:
            raise ValueError(f"unknown event: {event!r}")
    return {
        "delivered": delivered,
        "buffered": {p: sorted(buffered[p]) for p in names},
        "clocks": clock,
        "relations": relations,
    }
""",
    bugs=(
        ("        return stamp[sender] == mine[sender] + 1 and all(\n"
         "            stamp[k] <= mine[k] for k in names if k != sender)\n",
         "        return stamp[sender] == mine[sender] + 1\n"),
        ("            buffered[q].remove(msg)\n", "            buffered[q].remove(msg)\n            return\n"),
        ("            after = all(a[k] >= b[k] for k in names)\n", "            after = not before\n"),
        ("            if msg in known[q]:\n", "            if msg in buffered[q]:\n"),
        ("            msg = min(ready, key=lambda item: messages[item][0])\n", "            msg = ready[0]\n"),
    ),
    api=r"""
from core import run


def evaluate(processes, events):
    return run(processes, events)
""",
    public=r"""
from api import evaluate


def test_out_of_order_arrival_is_buffered():
    events = [("send", "p", "m1"), ("send", "p", "m2"), ("recv", "q", "m2"), ("recv", "q", "m1")]
    out = evaluate(["p", "q"], events)
    assert out["delivered"] == {"p": ["m1", "m2"], "q": ["m1", "m2"]}
    assert out["buffered"] == {"p": [], "q": []}
    assert out["clocks"] == {"p": {"p": 2, "q": 0}, "q": {"p": 2, "q": 0}}


def test_reply_waits_for_its_cause():
    events = [("send", "p", "ask"), ("recv", "q", "ask"), ("send", "q", "answer"),
              ("recv", "r", "answer"), ("relation", "ask", "answer"), ("relation", "answer", "ask")]
    out = evaluate(["p", "q", "r"], events)
    assert out["delivered"]["r"] == [] and out["buffered"]["r"] == ["answer"]
    assert out["relations"] == ["before", "after"]
    out = evaluate(["p", "q", "r"], events + [("recv", "r", "ask")])
    assert out["delivered"]["r"] == ["ask", "answer"] and out["buffered"]["r"] == []


def test_concurrent_messages():
    events = [("send", "p", "x"), ("send", "q", "y"), ("relation", "x", "y"), ("relation", "x", "x")]
    assert evaluate(["p", "q"], events)["relations"] == ["concurrent", "equal"]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _model(processes, events):
    # straightforward re-statement of the rules using tuple-valued clocks
    index = {p: i for i, p in enumerate(processes)}
    size = len(processes)
    clocks = {p: [0] * size for p in processes}
    done = {p: [] for p in processes}
    waiting = {p: [] for p in processes}
    stamps = {}
    relations = []
    for event in events:
        if event[0] == "send":
            _, p, msg = event
            clocks[p][index[p]] += 1
            stamps[msg] = (p, tuple(clocks[p]))
            done[p].append(msg)
        elif event[0] == "recv":
            _, q, msg = event
            if msg in done[q] or msg in waiting[q]:
                continue
            waiting[q].append(msg)
            progress = True
            while progress:
                progress = False
                for sender in sorted(processes):
                    for cand in waiting[q]:
                        owner, stamp = stamps[cand]
                        if owner != sender:
                            continue
                        expect = list(clocks[q])
                        expect[index[owner]] += 1
                        if stamp[index[owner]] == expect[index[owner]] and all(
                                s <= e for s, e in zip(stamp, expect)):
                            clocks[q][index[owner]] += 1
                            done[q].append(cand)
                            waiting[q].remove(cand)
                            progress = True
                            break
                    if progress:
                        break
        else:
            a, b = stamps[event[1]][1], stamps[event[2]][1]
            if event[1] == event[2]:
                relations.append("equal")
            elif all(x <= y for x, y in zip(a, b)):
                relations.append("before")
            elif all(x >= y for x, y in zip(a, b)):
                relations.append("after")
            else:
                relations.append("concurrent")
    return {"delivered": done, "buffered": {p: sorted(waiting[p]) for p in processes},
            "clocks": {p: dict(zip(processes, clocks[p])) for p in processes}, "relations": relations}


def _session(rng, processes, steps, duplicate_rate):
    events, sent = [], []
    for step in range(steps):
        roll = rng.random()
        if roll < 0.35 or not sent:
            msg = f"m{step:03d}"
            events.append(("send", rng.choice(processes), msg))
            sent.append(msg)
        elif roll < 0.9:
            events.append(("recv", rng.choice(processes), rng.choice(sent)))
            if rng.random() < duplicate_rate:
                events.append(events[-1])
        else:
            events.append(("relation", rng.choice(sent), rng.choice(sent)))
    return events, sent


def test_edges():
    assert evaluate([], []) == {"delivered": {}, "buffered": {}, "clocks": {}, "relations": []}
    assert evaluate(["solo"], [("send", "solo", 1), ("recv", "solo", 1), ("relation", 1, 1)]) == {
        "delivered": {"solo": [1]}, "buffered": {"solo": []}, "clocks": {"solo": {"solo": 1}},
        "relations": ["equal"]}
    # among several deliverable messages the smallest sender name goes first
    events = [("send", "s", "z"), ("recv", "q", "z"), ("recv", "p", "z"), ("send", "q", "x"),
              ("send", "p", "y"), ("recv", "r", "x"), ("recv", "r", "y"), ("recv", "r", "z")]
    out = evaluate(["s", "r", "q", "p"], events)
    assert out["delivered"]["r"] == ["z", "y", "x"]
    assert out["clocks"]["r"] == {"s": 1, "r": 0, "q": 1, "p": 1}
    assert out["clocks"]["q"] == {"s": 1, "r": 0, "q": 1, "p": 0}
    # duplicates of delivered or buffered messages are ignored
    events = [("send", "a", "m1"), ("send", "a", "m2"), ("recv", "b", "m2"), ("recv", "b", "m2"),
              ("recv", "b", "m1"), ("recv", "b", "m1"), ("recv", "b", "m2"), ("recv", "a", "m1")]
    out = evaluate(["a", "b"], events)
    assert out["delivered"] == {"a": ["m1", "m2"], "b": ["m1", "m2"]}
    assert out["buffered"] == {"a": [], "b": []}
    # a long causal chain arriving backwards is released in one cascade
    chain = [("send", "a", i) for i in range(30)]
    events = chain + [("recv", "b", i) for i in range(29, 0, -1)]
    out = evaluate(["a", "b"], events)
    assert out["delivered"]["b"] == [] and out["buffered"]["b"] == list(range(1, 30))
    out = evaluate(["a", "b"], events + [("recv", "b", 0)])
    assert out["delivered"]["b"] == list(range(30)) and out["clocks"]["b"] == {"a": 30, "b": 0}
    # relations
    events = [("send", "p", "a1"), ("send", "q", "b1"), ("recv", "q", "a1"), ("send", "q", "b2"),
              ("send", "p", "a2"), ("relation", "a1", "b1"), ("relation", "a1", "b2"),
              ("relation", "b2", "a1"), ("relation", "a2", "b2"), ("relation", "b1", "b2"),
              ("relation", "a2", "a1"), ("relation", "b2", "b2")]
    assert evaluate(["p", "q"], events)["relations"] == [
        "concurrent", "before", "after", "concurrent", "before", "after", "equal"]


def test_errors():
    for processes, bad in ((["p", "p"], []), (["p"], [("send", "x", "m")]), (["p"], [("recv", "p", "m")]),
                           (["p"], [("send", "p", "m"), ("send", "p", "m")]), (["p"], [("drop", "p", "m")]),
                           (["p"], [("send", "p")]), (["p"], [("send", "p", "m"), ("recv", "x", "m")]),
                           (["p"], [("send", "p", "m"), ("relation", "m", "n")]), (["p"], [("relation", "m", "m")]),
                           (["p", "q"], [("send", "p", "m"), ("recv", "q", "m", "extra")])):
        with pytest.raises(ValueError):
            evaluate(processes, bad)


def test_invariants():
    rng = random.Random(23101)
    for _ in range(150):
        processes = rng.sample(["p", "q", "r", "s", "t"], rng.randint(1, 4))
        events, sent = _session(rng, processes, rng.randint(5, 45), 0.2)
        out = evaluate(processes, events)
        assert out == _model(processes, events), events
        for p in processes:
            assert len(set(out["delivered"][p])) == len(out["delivered"][p])
            assert not set(out["delivered"][p]) & set(out["buffered"][p])
        # flooding every message everywhere empties all buffers and equalises the clocks
        flood = [("recv", p, msg) for msg in reversed(sent) for p in processes]
        rng.shuffle(flood)
        final = evaluate(processes, events + flood)
        assert all(not final["buffered"][p] for p in processes)
        assert all(sorted(final["delivered"][p]) == sorted(sent) for p in processes)
        assert all(final["clocks"][p] == final["clocks"][processes[0]] for p in processes)
        order = {p: {msg: i for i, msg in enumerate(final["delivered"][p])} for p in processes}
        checks = [("relation", a, b) for a in sent[:12] for b in sent[:12]]
        answers = evaluate(processes, events + checks)["relations"][-len(checks):] if checks else []
        for (_, a, b), answer in zip(checks, answers):
            if answer == "before":
                assert all(order[p][a] < order[p][b] for p in processes)


def test_stress():
    rng = random.Random(23102)
    processes = ["n%d" % i for i in range(6)]
    events, sent = _session(rng, processes, 1500, 0.1)
    assert evaluate(processes, events) == _model(processes, events)
""",
)

# ---------------------------------------------------------------------------------------
# 24. Replicated growable array (text CRDT)
# ---------------------------------------------------------------------------------------
_ho(
    "ho_24_crdt_rga_sequence",
    "Replicas of the collaborative text buffer diverge when operations arrive in "
    "different orders. Repair src/core.py so that evaluate() satisfies docs/spec.md.",
    spec=r"""
# Replicated growable array (RGA) merge

`evaluate(ops)` (in `src/api.py`) merges the operations one replica has received, in
the order given, and returns the resulting document. The result must depend only on
the **set** of operations, never on their arrival order or on repetitions: every
replica that has received the same operations shows the same text.

## Operations
- `("ins", id, anchor, ch)`: insert the string `ch` (normally one character) as a new
  element with identifier `id`, directly after the element `anchor`; `anchor` is
  `None` for "at the very beginning".
- `("del", id)`: delete the element `id` (it becomes an invisible tombstone and keeps
  its place, so other elements can still be anchored to it).

An identifier is a pair `(counter, replica)` with an `int` counter and a `str` replica
name; it may be given as a tuple or a list. Identifiers are compared as Python tuples
`(counter, replica)`.

Operations may arrive in any order (an insert before its anchor, a delete before the
insert it refers to) and may be repeated. A repeated insert with the same `id`, the
same anchor and the same `ch` is ignored; repeated deletes are ignored.

## Resulting document
1. An insert is *attached* when its anchor is `None`, or its anchor is the id of an
   attached insert. Inserts that are not attached (their anchor, or an anchor further
   up the chain, never arrived) are *pending* and are not part of the document.
2. The *children* of an anchor are the attached inserts that name it as their anchor.
   The document order is the pre-order walk that starts at the anchor `None` and, at
   every anchor, visits its children in **descending** id order, each child being
   followed by the walk of its own children. (So of two inserts after the same
   element, the one with the larger id ends up closer to that element.)
3. A delete whose target is attached turns that element into a tombstone. A delete
   whose target is not attached is *pending* and has no effect.

## Output
A dict with exactly these keys:
- `"text"`: the concatenation of `ch` over the attached, non-deleted elements in
  document order;
- `"visible"`: the ids (as tuples) of those elements, in the same order;
- `"tombstones"`: the number of attached elements that are deleted;
- `"pending"`: the number of distinct pending insert ids plus the number of distinct
  pending delete targets.

Example: `evaluate([("ins", (1, "a"), None, "x"), ("ins", (2, "b"), (1, "a"), "B"),
("ins", (2, "a"), (1, "a"), "A")])` gives the text `"xBA"` in every arrival order.

## Errors
Raise `ValueError` for an unknown operation name, a wrong number of fields, an id or
anchor that is not a `(int, str)` pair, a `ch` that is not a `str`, or two inserts with
the same id but a different anchor or `ch`.

## Limits
Up to `2 * 10**4` operations; anchor chains can be that long, so the walk must not rely
on recursion. Target complexity `O(n log n)`.
""",
    core=r"""
def _ident(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or not isinstance(value[0], int) or isinstance(value[0], bool)
            or not isinstance(value[1], str)):
        raise ValueError(f"bad identifier: {value!r}")
    return (value[0], value[1])


def merge(ops):
    inserts = {}       # id -> (anchor id or None, text)
    deletes = set()
    for op in ops:
        kind = op[0] if op else None
        if kind == "ins" and len(op) == 4:
            ident = _ident(op[1])
            anchor = None if op[2] is None else _ident(op[2])
            if not isinstance(op[3], str):
                raise ValueError("inserted content must be a string")
            entry = (anchor, op[3])
            if inserts.setdefault(ident, entry) != entry:
                raise ValueError(f"conflicting inserts for {ident!r}")
        elif kind == "del" and len(op) == 2:
            deletes.add(_ident(op[1]))
        else:
            raise ValueError(f"malformed operation: {op!r}")

    children = {}
    for ident, (anchor, _) in inserts.items():
        children.setdefault(anchor, []).append(ident)

    # pre-order walk, children in descending id order (the stack pops the largest first)
    order = []
    stack = sorted(children.get(None, ()))
    while stack:
        ident = stack.pop()
        order.append(ident)
        stack.extend(sorted(children.get(ident, ())))

    attached = set(order)
    visible = [ident for ident in order if ident not in deletes]
    return {
        "text": "".join(inserts[ident][1] for ident in visible),
        "visible": visible,
        "tombstones": len(order) - len(visible),
        "pending": (len(inserts) - len(order)) + sum(1 for ident in deletes if ident not in attached),
    }
""",
    starter_core=r"""
def merge(ops):
    # elements in document order: [id, text, deleted]
    elements = []
    for op in ops:
        if op[0] == "ins":
            _, ident, anchor, ch = op
            ident = tuple(ident)
            position = 0
            if anchor is not None:
                anchor = tuple(anchor)
                for index, element in enumerate(elements):
                    if element[0] == anchor:
                        position = index + 1
                        break
            # newer concurrent inserts stay closer to the anchor: skip over them
            while position < len(elements) and elements[position][0][0] > ident[0]:
                position += 1
            elements.insert(position, [ident, ch, False])
        elif op[0] == "del":
            target = tuple(op[1])
            for element in elements:
                if element[0] == target:
                    element[2] = True
        else:
            raise ValueError(f"malformed operation: {op!r}")
    visible = [element for element in elements if not element[2]]
    return {
        "text": "".join(element[1] for element in visible),
        "visible": [element[0] for element in visible],
        "tombstones": len(elements) - len(visible),
        "pending": 0,
    }
""",
    api=r"""
from core import merge


def evaluate(ops):
    return merge(ops)
""",
    public=r"""
from api import evaluate


def test_sequential_typing():
    ops = [("ins", (1, "a"), None, "H"), ("ins", (2, "a"), (1, "a"), "i"), ("ins", (3, "a"), (2, "a"), "!")]
    assert evaluate(ops) == {"text": "Hi!", "visible": [(1, "a"), (2, "a"), (3, "a")],
                             "tombstones": 0, "pending": 0}


def test_concurrent_inserts_converge():
    first = ("ins", (1, "a"), None, "x")
    left = ("ins", (2, "a"), (1, "a"), "A")
    right = ("ins", (2, "b"), (1, "a"), "B")
    assert evaluate([first, left, right])["text"] == "xBA"
    assert evaluate([first, right, left])["text"] == "xBA"


def test_delete_can_arrive_before_its_insert():
    ops = [("del", (2, "a")), ("ins", (2, "a"), (1, "a"), "b"), ("ins", (3, "a"), (2, "a"), "c"),
           ("ins", (1, "a"), None, "a")]
    assert evaluate(ops) == {"text": "ac", "visible": [(1, "a"), (3, "a")], "tombstones": 1, "pending": 0}
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _oracle(ops):
    inserts, deletes = {}, set()
    for op in ops:
        if op[0] == "ins":
            inserts[tuple(op[1])] = (None if op[2] is None else tuple(op[2]), op[3])
        else:
            deletes.add(tuple(op[1]))
    order = []
    frontier = [None]
    # level-free formulation: repeatedly splice the sorted children behind their anchor
    placed = {None}
    rows = [None]
    changed = True
    while changed:
        changed = False
        fresh = []
        for anchor in rows:
            fresh.append(anchor)
            if anchor in frontier:
                kids = sorted((i for i, (a, _) in inserts.items() if a == anchor and i not in placed),
                              reverse=True)
                if kids:
                    changed = True
                fresh.extend(kids)
                placed.update(kids)
        frontier = [i for i in fresh if i not in rows]
        rows = fresh
    order = [i for i in rows if i is not None]
    visible = [i for i in order if i not in deletes]
    return {"text": "".join(inserts[i][1] for i in visible), "visible": visible,
            "tombstones": len(order) - len(visible),
            "pending": len(inserts) - len(order) + len([d for d in deletes if d not in set(order)])}


def _collaborate(rng, replicas, steps):
    # replicas edit their own view and occasionally pull everything another replica knows
    known = {r: [] for r in replicas}
    everything = []
    for _ in range(steps):
        r = rng.choice(replicas)
        roll = rng.random()
        if roll < 0.25:
            other = rng.choice(replicas)
            known[r] += [op for op in known[other] if op not in known[r]]
            continue
        view = _oracle(known[r])
        ids = [tuple(op[1]) for op in known[r] if op[0] == "ins"]
        if roll < 0.45 and view["visible"]:
            op = ("del", rng.choice(view["visible"]))
        else:
            counter = max((i[0] for i in ids), default=0) + 1
            anchor = rng.choice(ids + [None]) if rng.random() < 0.7 or not view["visible"] else view["visible"][-1]
            op = ("ins", (counter, r), anchor, rng.choice("abcdefgh"))
        known[r].append(op)
        everything.append(op)
    return everything, known


def test_edges():
    empty = {"text": "", "visible": [], "tombstones": 0, "pending": 0}
    assert evaluate([]) == empty
    assert evaluate([("del", (1, "a"))]) == {"text": "", "visible": [], "tombstones": 0, "pending": 1}
    assert evaluate([("ins", (5, "z"), (4, "z"), "q"), ("ins", (6, "z"), (5, "z"), "r"), ("del", (6, "z")),
                     ("del", (6, "z"))]) == {"text": "", "visible": [], "tombstones": 0, "pending": 3}
    # ids given as lists, repeated operations, multi-character content
    ops = [("ins", [1, "a"], None, "ab"), ("ins", (1, "a"), None, "ab"), ("ins", [2, "a"], [1, "a"], ""),
           ("del", [1, "a"]), ("del", (1, "a")), ("ins", (3, "b"), [2, "a"], "cd")]
    assert evaluate(ops) == {"text": "cd", "visible": [(2, "a"), (3, "b")], "tombstones": 1, "pending": 0}
    # the tie on the counter is broken by the replica name, in every arrival order
    head = ("ins", (1, "a"), None, "-")
    kids = [("ins", (2, name), (1, "a"), name) for name in "abc"] + [("ins", (3, "a"), (1, "a"), "N")]
    for order in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2), (2, 0, 3, 1)):
        assert evaluate([head] + [kids[i] for i in order])["text"] == "-Ncba"
        assert evaluate([kids[i] for i in order] + [head])["text"] == "-Ncba"
    # a newer sibling goes in front of an older sibling's whole subtree
    ops = [head, ("ins", (2, "a"), (1, "a"), "A"), ("ins", (3, "a"), (2, "a"), "B"),
           ("ins", (4, "a"), (3, "a"), "C"), ("ins", (2, "b"), (1, "a"), "x"), ("ins", (9, "b"), None, "^"),
           ("ins", (0, "b"), None, "$")]
    assert evaluate(ops)["text"] == "^-xABC$"
    assert evaluate(ops[::-1])["text"] == "^-xABC$"
    # deleted anchors still anchor; self-anchored and cyclic inserts stay pending
    ops = [head, ("ins", (2, "a"), (1, "a"), "A"), ("del", (1, "a")), ("ins", (7, "q"), (7, "q"), "?"),
           ("ins", (8, "q"), (9, "q"), "?"), ("ins", (9, "q"), (8, "q"), "?"), ("del", (8, "q"))]
    assert evaluate(ops) == {"text": "A", "visible": [(2, "a")], "tombstones": 1, "pending": 4}


def test_errors():
    good = ("ins", (1, "a"), None, "x")
    for bad in ([("ins", (1, "a"), None, "x"), ("ins", (1, "a"), None, "y")],
                [good, ("ins", (2, "a"), (1, "a"), "y"), ("ins", (2, "a"), None, "y")],
                [("move", (1, "a"))], [("ins", (1, "a"), None)], [("del",)], [("del", (1, "a"), 2)],
                [("ins", ("1", "a"), None, "x")], [("ins", (1, 2), None, "x")], [("ins", (1, "a", 3), None, "x")],
                [("ins", (1, "a"), "root", "x")], [("ins", (1, "a"), None, 5)], [("del", 7)], [good, ()]):
        with pytest.raises(ValueError):
            evaluate(bad)


def test_invariants():
    rng = random.Random(24101)
    for _ in range(120):
        replicas = ["r%d" % i for i in range(rng.randint(1, 4))]
        ops, known = _collaborate(rng, replicas, rng.randint(1, 30))
        want = _oracle(ops)
        assert want["pending"] == 0
        for _ in range(4):
            shuffled = ops + rng.sample(ops, rng.randint(0, len(ops)))
            rng.shuffle(shuffled)
            assert evaluate(shuffled) == want, shuffled
        for r in replicas:
            assert evaluate(known[r]) == _oracle(known[r])
        partial = rng.sample(ops, rng.randint(0, len(ops)))
        assert evaluate(partial) == _oracle(partial), partial
    for _ in range(150):
        # arbitrary identifiers and anchors, including missing ones
        ids = list({(rng.randint(1, 6), rng.choice("abc")) for _ in range(rng.randint(1, 9))})
        ops = []
        for ident in ids:
            anchor = rng.choice(ids + [None, None, (99, "zz")])
            ops.append(("ins", ident, anchor, rng.choice("xyz")))
        ops += [("del", rng.choice(ids + [(42, "no")])) for _ in range(rng.randint(0, 4))]
        rng.shuffle(ops)
        assert evaluate(ops) == _oracle(ops), ops


def test_stress():
    rng = random.Random(24102)
    n = 6000
    chain = [("ins", (i + 1, "w"), (i, "w") if i else None, "abcdefghij"[i % 10]) for i in range(n)]
    deletions = [("del", (i + 1, "w")) for i in range(0, n, 3)]
    ops = chain + deletions
    rng.shuffle(ops)
    out = evaluate(ops)
    assert out["text"] == "".join("abcdefghij"[i % 10] for i in range(n) if i % 3)
    assert out["tombstones"] == len(deletions) and out["pending"] == 0
    assert evaluate(chain[1:] + deletions)["pending"] == n - 1 + len(deletions)
    star = [("ins", (i, "s"), None, chr(97 + i % 26)) for i in range(1, 4001)]
    rng.shuffle(star)
    assert evaluate(star)["visible"] == [(i, "s") for i in range(4000, 0, -1)]
""",
)

# ---------------------------------------------------------------------------------------
# 25. Cooperative scheduler with priorities, aging, dependencies and cancellation
# ---------------------------------------------------------------------------------------
_ho(
    "ho_25_priority_aging_scheduler",
    "The cooperative scheduler starves low-priority work, ages tasks that are not even "
    "runnable and only cancels direct dependents. Repair src/core.py so that evaluate() "
    "satisfies docs/spec.md.",
    spec=r"""
# Cooperative priority scheduler with aging

`evaluate(tasks, cancels=(), aging=3)` (in `src/api.py`) simulates a single-worker
cooperative scheduler in discrete ticks `0, 1, 2, ...` and returns its trace.

## Input
- `tasks`: list of `(name, priority, duration, deps)`: a unique `str` name, an `int`
  base priority (larger runs first), an `int` duration `>= 1` (the number of ticks of
  work the task needs) and a list of names of tasks that must be *done* before it may
  run. Repeated names inside `deps` have no extra meaning.
- `cancels`: list of `(tick, name)` requests (`tick >= 0`).
- `aging`: `int >= 1`.

Inputs must not be mutated.

## Task state
Every task is `pending`, `done` or `cancelled`. A task is *ready* when it is pending and
all its dependencies are done. Each task has a counter `wait`, initially `0`, and its
*effective priority* is `priority + wait // aging`.

## One tick `t`
1. **Cancellation.** For each request `(t, name)` in the order they appear in
   `cancels`: if the task is pending, it is cancelled together with every pending task
   that depends on it directly or transitively. For the tasks cancelled by this
   request, `("cancel", t, task)` is appended to the trace in ascending name order.
   A request for a done or already cancelled task does nothing.
2. **Termination.** If no task is ready, the simulation ends (requests for later ticks
   are ignored).
3. **Selection.** Among the ready tasks choose the one with the highest effective
   priority; ties go to the larger `wait`; remaining ties go to the smallest name.
4. **Run.** Append `("run", t, chosen)`. The chosen task performs one tick of work and
   its `wait` is reset to `0`. Every other task that was ready in step 3 gets
   `wait += 1`. Tasks that are not ready never accumulate `wait`.
5. **Completion.** If the chosen task has now worked `duration` ticks it becomes done:
   append `("done", t, chosen)` and record `finish[chosen] = t`. Tasks that become
   ready because of this can first be selected at tick `t + 1`.

## Output
A dict with exactly these keys:
- `"trace"`: the list of trace tuples in order;
- `"finish"`: `{name: tick}` for every done task;
- `"cancelled"`: ascending list of the cancelled task names.

Example: `evaluate([("hi", 5, 6, []), ("lo", 3, 1, [])], aging=2)` runs `hi` at ticks
0-3; at tick 4 both have effective priority 5 and `lo` has waited longer, so `lo` runs
(and finishes); `hi` finishes at tick 6: `finish == {"lo": 4, "hi": 6}`.

## Errors
Raise `ValueError` for duplicate task names, a duration `< 1`, a dependency on an
unknown task, a dependency cycle (including a task depending on itself), `aging < 1`, a
cancel request with an unknown task name or a negative tick.

## Limits
Up to 300 tasks and 5000 ticks of total work.
""",
    core=r"""
def simulate(tasks, cancels, aging):
    if aging < 1:
        raise ValueError("aging must be at least 1")
    priority = {}
    remaining = {}
    deps = {}
    for name, base, duration, requires in tasks:
        if name in priority:
            raise ValueError(f"duplicate task {name!r}")
        if duration < 1:
            raise ValueError(f"task {name!r} needs a positive duration")
        priority[name] = base
        remaining[name] = duration
        deps[name] = tuple(dict.fromkeys(requires))
    dependents = {name: [] for name in priority}
    for name, requires in deps.items():
        for dep in requires:
            if dep not in priority:
                raise ValueError(f"unknown dependency {dep!r}")
            dependents[dep].append(name)

    # reject dependency cycles
    unmet = {name: len(requires) for name, requires in deps.items()}
    free = [name for name, count in unmet.items() if count == 0]
    released = 0
    while free:
        name = free.pop()
        released += 1
        for follower in dependents[name]:
            unmet[follower] -= 1
            if unmet[follower] == 0:
                free.append(follower)
    if released != len(priority):
        raise ValueError("dependency cycle")

    requests = {}
    for tick, name in cancels:
        if name not in priority:
            raise ValueError(f"unknown task {name!r}")
        if tick < 0:
            raise ValueError("negative tick")
        requests.setdefault(tick, []).append(name)

    wait = {name: 0 for name in priority}
    done = set()
    cancelled = set()
    finish = {}
    trace = []
    tick = 0
    while True:
        for name in requests.get(tick, ()):
            batch = set()
            stack = [name]
            while stack:
                current = stack.pop()
                if current in batch or current in done or current in cancelled:
                    continue
                batch.add(current)
                stack.extend(dependents[current])
            for victim in sorted(batch):
                cancelled.add(victim)
                trace.append(("cancel", tick, victim))
        ready = [name for name in priority
                 if name not in done and name not in cancelled
                 and all(dep in done for dep in deps[name])]
        if not ready:
            break
        chosen = min(ready, key=lambda name: (-(priority[name] + wait[name] // aging), -wait[name], name))
        trace.append(("run", tick, chosen))
        for name in ready:
            wait[name] += 1
        wait[chosen] = 0
        remaining[chosen] -= 1
        if remaining[chosen] == 0:
            done.add(chosen)
            finish[chosen] = tick
            trace.append(("done", tick, chosen))
        tick += 1
    return {"trace": trace, "finish": finish, "cancelled": sorted(cancelled)}
""",
    bugs=(
        ("        chosen = min(ready, key=lambda name: (-(priority[name] + wait[name] // aging), -wait[name], name))\n",
         "        chosen = min(ready, key=lambda name: (-(priority[name] + wait[name] // aging), name))\n"),
        ("        for name in ready:\n            wait[name] += 1\n        wait[chosen] = 0\n",
         "        for name in priority:\n            wait[name] += 1\n"),
        ("                stack.extend(dependents[current])\n",
         "                if current == name:\n                    stack.extend(dependents[current])\n"),
    ),
    api=r"""
from core import simulate


def evaluate(tasks, cancels=(), aging=3):
    return simulate(tasks, cancels, aging)
""",
    public=r"""
from api import evaluate


def test_priorities_and_dependencies():
    tasks = [("a", 1, 2, []), ("b", 5, 1, []), ("c", 9, 1, ["a"])]
    out = evaluate(tasks, aging=10)
    assert out["trace"] == [("run", 0, "b"), ("done", 0, "b"), ("run", 1, "a"), ("run", 2, "a"),
                            ("done", 2, "a"), ("run", 3, "c"), ("done", 3, "c")]
    assert out["finish"] == {"b": 0, "a": 2, "c": 3} and out["cancelled"] == []


def test_aging_lets_low_priority_work_through():
    out = evaluate([("hi", 5, 6, []), ("lo", 3, 1, [])], aging=2)
    assert [name for kind, _, name in out["trace"] if kind == "run"] == ["hi", "hi", "hi", "hi", "lo", "hi", "hi"]
    assert out["finish"] == {"lo": 4, "hi": 6}


def test_cancellation_propagates_to_all_dependents():
    tasks = [("a", 5, 2, []), ("b", 5, 1, ["a"]), ("c", 5, 1, ["b"]), ("d", 1, 1, [])]
    out = evaluate(tasks, cancels=[(1, "a")], aging=100)
    assert out["trace"] == [("run", 0, "a"), ("cancel", 1, "a"), ("cancel", 1, "b"), ("cancel", 1, "c"),
                            ("run", 1, "d"), ("done", 1, "d")]
    assert out["finish"] == {"d": 1} and out["cancelled"] == ["a", "b", "c"]
""",
    hidden=r"""
import random

import pytest

from api import evaluate


def _model(tasks, cancels, aging):
    # event-by-event re-statement of the rules with explicit per-task records
    table = {name: {"pri": pri, "left": dur, "deps": set(deps), "wait": 0, "state": "pending"}
             for name, pri, dur, deps in tasks}
    trace, finish = [], {}
    tick = 0
    while True:
        for when, name in cancels:
            if when != tick or table[name]["state"] != "pending":
                continue
            doomed = {name}
            grew = True
            while grew:
                grew = False
                for other, record in table.items():
                    if other not in doomed and record["state"] == "pending" and record["deps"] & doomed:
                        doomed.add(other)
                        grew = True
            for victim in sorted(doomed):
                table[victim]["state"] = "cancelled"
                trace.append(("cancel", tick, victim))
        ready = sorted(name for name, record in table.items() if record["state"] == "pending"
                       and all(table[d]["state"] == "done" for d in record["deps"]))
        if not ready:
            break
        best = ready[0]
        for name in ready[1:]:
            mine = (table[name]["pri"] + table[name]["wait"] // aging, table[name]["wait"])
            top = (table[best]["pri"] + table[best]["wait"] // aging, table[best]["wait"])
            if mine > top:
                best = name
        trace.append(("run", tick, best))
        for name in ready:
            table[name]["wait"] = 0 if name == best else table[name]["wait"] + 1
        table[best]["left"] -= 1
        if table[best]["left"] == 0:
            table[best]["state"] = "done"
            finish[best] = tick
            trace.append(("done", tick, best))
        tick += 1
    return {"trace": trace, "finish": finish,
            "cancelled": sorted(n for n, record in table.items() if record["state"] == "cancelled")}


def _runs(out):
    return [name for kind, _, name in out["trace"] if kind == "run"]


def test_edges():
    assert evaluate([]) == {"trace": [], "finish": {}, "cancelled": []}
    assert evaluate([], cancels=[], aging=1) == {"trace": [], "finish": {}, "cancelled": []}
    # blocked tasks do not age, and a task's wait restarts after it runs
    tasks = [("root", 9, 3, []), ("child", 1, 1, ["root"]), ("other", 3, 5, [])]
    out = evaluate(tasks, aging=2)
    assert _runs(out) == ["root", "root", "root", "other", "other", "other", "other", "child", "other"]
    assert out["finish"] == {"root": 2, "child": 7, "other": 8}
    # equal priorities rotate because the longest waiter wins ties
    out = evaluate([("b", 0, 2, []), ("a", 0, 2, []), ("c", 0, 2, [])], aging=50)
    assert _runs(out) == ["a", "b", "c", "a", "b", "c"]
    # default aging is 3
    out = evaluate([("big", 2, 5, []), ("small", 1, 1, [])])
    assert _runs(out) == ["big", "big", "big", "small", "big", "big"]
    # repeated dependency names, and negative priorities
    out = evaluate([("x", -5, 1, ["y", "y"]), ("y", -9, 2, [])], aging=1)
    assert out["trace"] == [("run", 0, "y"), ("run", 1, "y"), ("done", 1, "y"), ("run", 2, "x"), ("done", 2, "x")]
    tasks = [("a", 1, 1, []), ("b", 1, 1, ["a"])]
    cancels = [(0, "b")]
    evaluate(tasks, cancels)
    assert tasks == [("a", 1, 1, []), ("b", 1, 1, ["a"])] and cancels == [(0, "b")]


def test_cancellation():
    tasks = [("a", 5, 2, []), ("b", 4, 2, ["a"]), ("c", 3, 1, ["b"]), ("d", 2, 1, ["a"]),
             ("e", 1, 1, ["c", "d"]), ("z", 0, 1, [])]
    # cancelling in the middle of the chain keeps finished work and spares independent tasks
    out = evaluate(tasks, cancels=[(3, "b")], aging=100)
    assert out["trace"] == [("run", 0, "a"), ("run", 1, "a"), ("done", 1, "a"), ("run", 2, "b"),
                            ("cancel", 3, "b"), ("cancel", 3, "c"), ("cancel", 3, "e"),
                            ("run", 3, "d"), ("done", 3, "d"), ("run", 4, "z"), ("done", 4, "z")]
    assert out["finish"] == {"a": 1, "d": 3, "z": 4} and out["cancelled"] == ["b", "c", "e"]
    # requests in one tick are handled in list order; later duplicates and done tasks are no-ops
    out = evaluate(tasks, cancels=[(2, "e"), (2, "a"), (2, "c"), (2, "e"), (2, "c")], aging=100)
    assert [entry for entry in out["trace"] if entry[0] == "cancel"] == [("cancel", 2, "e"), ("cancel", 2, "c")]
    assert out["finish"] == {"a": 1, "b": 3, "d": 4, "z": 5}
    # everything cancelled at tick 0; requests after the end are ignored
    out = evaluate(tasks, cancels=[(0, "z"), (0, "a"), (50, "a")], aging=1)
    assert out["trace"] == [("cancel", 0, "z")] + [("cancel", 0, name) for name in "abcde"]
    assert out["finish"] == {} and out["cancelled"] == ["a", "b", "c", "d", "e", "z"]
    out = evaluate([("only", 1, 2, [])], cancels=[(7, "only")])
    assert out == {"trace": [("run", 0, "only"), ("run", 1, "only"), ("done", 1, "only")],
                   "finish": {"only": 1}, "cancelled": []}


def test_errors():
    ok = [("a", 1, 1, []), ("b", 1, 1, ["a"])]
    for tasks, cancels, aging in (
            ([("a", 1, 1, []), ("a", 2, 1, [])], [], 3), ([("a", 1, 0, [])], [], 3), ([("a", 1, 1, ["x"])], [], 3),
            ([("a", 1, 1, ["a"])], [], 3), ([("a", 1, 1, ["b"]), ("b", 1, 1, ["a"])], [], 3),
            (ok + [("c", 1, 1, ["e"]), ("d", 1, 1, ["c"]), ("e", 1, 1, ["d"])], [], 3),
            (ok, [], 0), (ok, [(0, "zz")], 3), (ok, [(-1, "a")], 3), (ok, [(99, "zz")], 3)):
        with pytest.raises(ValueError):
            evaluate(tasks, cancels, aging)


def test_invariants():
    rng = random.Random(25101)
    for _ in range(300):
        count = rng.randint(1, 8)
        names = rng.sample(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], count)
        tasks = []
        for i, name in enumerate(names):
            deps = [rng.choice(names[:i]) for _ in range(rng.randint(0, 2))] if i else []
            tasks.append((name, rng.randint(0, 4), rng.randint(1, 4), deps))
        rng.shuffle(tasks)
        cancels = [(rng.randint(0, 12), rng.choice(names)) for _ in range(rng.choice((0, 0, 1, 2, 3)))]
        aging = rng.randint(1, 4)
        out = evaluate(tasks, cancels, aging)
        assert out == _model(tasks, cancels, aging), (tasks, cancels, aging)
        ticks = [tick for kind, tick, _ in out["trace"] if kind == "run"]
        assert ticks == list(range(len(ticks)))
        for name, _, duration, _ in tasks:
            worked = _runs(out).count(name)
            assert worked == duration if name in out["finish"] else worked < duration
        assert set(out["finish"]) | set(out["cancelled"]) == set(names) or cancels


def test_stress():
    rng = random.Random(25102)
    names = [f"task{i:03d}" for i in range(120)]
    tasks = [(name, rng.randint(0, 9), rng.randint(1, 6),
              [rng.choice(names[:i]) for _ in range(rng.randint(0, 3))] if i else [])
             for i, name in enumerate(names)]
    cancels = [(rng.randint(0, 300), rng.choice(names)) for _ in range(10)]
    out = evaluate(tasks, cancels, aging=4)
    assert out == _model(tasks, cancels, 4)
    assert len(out["finish"]) + len(out["cancelled"]) == 120
""",
)

HELDOUT50_A: tuple[RealisticTask, ...] = tuple(_TASKS)

if len(HELDOUT50_A) != 25 or len({task.task_id for task in HELDOUT50_A}) != 25:
    raise RuntimeError("HeldOut50 part A must contain exactly 25 distinct tasks")
if HIDDEN in {name for task in HELDOUT50_A for name in task.files}:
    raise RuntimeError("hidden tests must not ship with the starter files")
