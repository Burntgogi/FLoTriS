"""Development benchmark for multi-turn repair and single-turn direct coding."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from subprocess import TimeoutExpired
from textwrap import dedent, indent

from .bench_realistic import (
    HIDDEN, PUBLIC, RealisticTask, _run_pytest_warm_batch, _run_real_pytest, _source,
)


def _clean(s):
    return dedent(s).strip() + "\n"


def _test(name, body):
    return f"def test_{name}():\n" + indent(_clean(body), "    ")


def _task(name, spec, starter, reference, public, property_test, stress):
    """Each checkout has its own API module and algorithm dependency."""
    paths = ("src/api.py", "src/core.py")
    fixed = dict(zip(paths, map(_clean, reference), strict=True))
    files = dict(zip(paths, map(_clean, starter), strict=True))
    header = "from api import evaluate\n"
    return RealisticTask(
        task_id=name, family=name,
        prompt=f"Repair {name}. Read docs/spec.md and run the public tests.",
        files={**files, "docs/spec.md": spec + "\n", PUBLIC: header + _test("public", public)},
        hidden_test=(header + _test("property", property_test)
                     + _test("stress", "from time import perf_counter\nstarted = perf_counter()\n"
                             + _clean(stress) + "assert perf_counter() - started < 2.0")),
        reference_edits={p: code for p, code in fixed.items() if files[p] != code},
        public_test_count=1, hidden_test_count=2,
    )


# Iterative postorder and transpose traversal keep long implication chains safe.
_SCC = """
def components(graph):
    reverse = [[] for _ in graph]
    for u, edges in enumerate(graph):
        for v in edges:
            reverse[v].append(u)
    seen, order = set(), []
    for root in range(len(graph)):
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(graph[root]))]
        while stack:
            u, edges = stack[-1]
            v = next(edges, None)
            if v is None:
                order.append(u)
                stack.pop()
            elif v not in seen:
                seen.add(v)
                stack.append((v, iter(graph[v])))
    labels = [-1] * len(graph)
    for index, root in enumerate(reversed(order)):
        if labels[root] >= 0:
            continue
        labels[root] = index
        todo = [root]
        while todo:
            for v in reverse[todo.pop()]:
                if labels[v] < 0:
                    labels[v] = index
                    todo.append(v)
    return labels
"""
_WEAK = """
def components(graph):
    # Group nodes connected by dependencies.
    neighbors = [set(row) for row in graph]
    for u, row in enumerate(graph):
        for v in row:
            neighbors[v].add(u)
    labels = [-1] * len(graph)
    for u in range(len(graph)):
        if labels[u] >= 0:
            continue
        stack = [u]
        labels[u] = u
        while stack:
            for v in neighbors[stack.pop()]:
                if labels[v] < 0:
                    labels[v] = u
                    stack.append(v)
    return labels
"""
_ROUTE = """
from core import components

def evaluate(cost, edges, start, end):
    graph = [[] for _ in cost]
    for u, v in edges:
        graph[u].append(v)
    labels = components(graph)
    name, weight, dag = {}, {}, {}
    for u, group in enumerate(labels):
        name.setdefault(group, u)
        weight[group] = weight.get(group, 0) + cost[u]
        dag.setdefault(group, set())
    for u, v in edges:
        a, b = labels[u], labels[v]
        if a != b:
            dag[a].add(b)
    goal = labels[end]
    best, successor = {goal: weight[goal]}, {}
    for a in range(len(graph) - 1, -1, -1):
        if a == goal or a not in dag:
            continue
        choice = min(((best[b], name[b], b) for b in dag[a] if b in best), default=None)
        if choice is not None:
            best[a] = weight[a] + choice[0]
            successor[a] = choice[2]
    a = labels[start]
    if a not in best:
        return None
    path = [name[a]]
    while a != goal:
        a = successor[a]
        path.append(name[a])
    return best[labels[start]], path
"""
_ROUTE_TASK = _task(
    "scc_condensation_dag",
    "evaluate(cost, edges, start, end): vertices are 0..len(cost)-1. Contract each strongly "
    "connected component to its smallest vertex ID with weight equal to its cost sum. Return "
    "(minimum inclusive route weight, lexicographically smallest list of component IDs), "
    "or None if unreachable. Costs may be negative. O(V+E) expected time and space.",
    (_ROUTE.replace("weight[a] + choice[0]", "choice[0]"), _WEAK), (_ROUTE, _SCC),
    "assert evaluate([3,2,1,4], [(0,1),(1,0),(0,2),(2,3)], 0,3) == (10,[0,2,3])",
    """
    from random import Random
    rng = Random(128)
    for _ in range(100):
        n = 7
        edges = [(i,j) for i in range(n) for j in range(n) if rng.random() < .18]
        cost = [rng.randrange(-3,5) for i in range(n)]
        reach = [{i} | {j for a,j in edges if a == i} for i in range(n)]
        for k in range(n):
            for row in reach:
                if k in row:
                    row.update(reach[k])
        group = [min(j for j in reach[i] if i in reach[j]) for i in range(n)]
        def routes(path):
            u = path[-1]
            if u == group[6]:
                yield sum(c for c,g in zip(cost,group) if g in path), path
                return
            for a,b in edges:
                if group[a] == u and group[b] != u:
                    yield from routes(path+[group[b]])
        assert evaluate(cost, edges, 0,6) == min(routes([group[0]]), default=None)
    edges = [(0,4),(4,2),(2,6),(0,3),(3,5),(5,6)]
    assert evaluate([1]*7,edges,0,6)==(4,[0,3,5,6])
    """,
    """
    n = 18000
    edges = [(i,i+1) for i in range(n-1)] + [(i+1,i) for i in range(0,n,2)]
    assert evaluate([1]*n,edges,0,n-1) == (n,list(range(0,n,2)))
    """,
)

_SAT = """
from core import components

def evaluate(n, clauses, forced):
    def literal(x):
        return 2*(abs(x)-1) + (x < 0)
    graph = [[] for _ in range(2*n)]
    for a,b in clauses:
        u,v = literal(a),literal(b)
        graph[u^1].append(v)
        graph[v^1].append(u)
    for x in forced:
        u = literal(x)
        graph[u^1].append(u)
    group = components(graph)
    if any(group[i] == group[i+1] for i in range(0,2*n,2)):
        return None
    return [group[i] > group[i+1] for i in range(0,2*n,2)]
"""
_SAT_TASK = _task(
    "two_sat_implication", "evaluate(n, clauses, forced) returns any satisfying list of n bools "
    "or None. Each clause is a pair of signed, 1-based literals. Every forced literal must hold. "
    "Handle contradictory assumptions and repeated variables in O(n + clauses + forced).",
    (_SAT.replace("graph[v^1].append(u)", "# Process the first implication only."), _WEAK),
    (_SAT, _SCC), "assert evaluate(2,[(-1,2)],[1]) == [True,True]",
    """
    from itertools import product
    from random import Random
    rng = Random(42)
    for _ in range(100):
        lit = lambda: rng.choice([-1,1])*rng.randint(1,6)
        clauses = [(lit(),lit()) for _ in range(12)]
        forced = [lit(),lit()]
        def valid(bits):
            value = lambda x: bits[abs(x)-1] == (x>0)
            return all(value(x) for x in forced) and all(value(a) or value(b) for a,b in clauses)
        result = evaluate(6,clauses,forced)
        if result is None:
            assert not any(valid(bits) for bits in product([True,False],repeat=6))
        else:
            assert len(result)==6 and all(type(b) is bool for b in result) and valid(result)
    """,
    """
    clauses = [(-i,i+1) for i in range(1,400)]
    assert evaluate(400,clauses,[1]) == [True]*400
    assert evaluate(400,clauses,[1,-400]) is None
    """,
)

_MVCC = """
from core import acyclic

def evaluate(transactions, serializable):
    committed, owners, readers, edges = [], {}, {}, {}
    aborted = []
    for tid, reads, writes in sorted(transactions):
        if any(key in owners for key in writes):
            aborted.append(tid)
            continue
        after = {owners[key] for key in reads if key in owners}
        before = {other for key in writes for other in readers.get(key, ())}
        edges[tid] = after
        for other in before:
            edges[other].add(tid)
        if serializable and not acyclic(edges):
            aborted.append(tid)
            del edges[tid]
            for other in before:
                edges[other].remove(tid)
            continue
        committed.append(tid)
        for key in writes:
            owners[key] = tid
        for key in reads:
            readers.setdefault(key, set()).add(tid)
    return committed, aborted
"""
_ACYCLIC = """
def acyclic(edges):
    incoming = dict.fromkeys(edges, 0)
    for targets in edges.values():
        for v in targets:
            incoming[v] += 1
    ready = [u for u in edges if not incoming[u]]
    visited = 0
    while ready:
        visited += 1
        for v in edges[ready.pop()]:
            incoming[v] -= 1
            if not incoming[v]:
                ready.append(v)
    return visited == len(edges)
"""
_MVCC_TASK = _task(
    "mvcc_ssi_scheduler", "evaluate(transactions, serializable) returns (committed, aborted) ID "
    "lists. All transactions start at the same snapshot and read original values. Each tuple "
    "contains a unique integer ID, read keys and written keys. Decide in ascending ID order. "
    "Reject write/write conflicts with any committed writer. In serializable mode also reject "
    "a candidate if adding it creates a dependency cycle: readers precede other writers of "
    "the same key. Aborts must undo all tentative dependencies.",
    (_MVCC.replace("for tid, reads, writes in sorted(transactions):","for tid, reads, writes in transactions:"),
     "def acyclic(edges):\n    return all(u not in edges[v] for u in edges for v in edges[u])"),
    (_MVCC,_ACYCLIC),
    "assert evaluate([(2,['a'],['c']),(0,['b'],['a']),(1,['c'],['b'])],True) == ([0,1],[2])",
    """
    from random import Random
    from itertools import permutations
    rng = Random(17)
    for _ in range(45):
        rows = [(i,rng.sample(range(7),2),rng.sample(range(7),1)) for i in range(6)]
        for serial in (False,True):
            ok,bad = [],[]
            for i,r,w in rows:
                subset = ok+[i]
                possible = any(all(not(set(rows[a][2]) & set(rows[b][1]))
                                   for k,a in enumerate(p) for b in p[k+1:])
                               for p in permutations(subset)) if serial else True
                if possible and all(not(set(w) & set(rows[a][2])) for a in ok):
                    ok.append(i)
                else:
                    bad.append(i)
            assert evaluate(rows[::-1],serial) == (ok,bad)
    """,
    """
    n = 500
    rows = [(i,[(i+1)%n],[i]) for i in range(n)]
    assert evaluate(rows,True) == (list(range(n-1)),[n-1])
    assert evaluate(rows,False) == (list(range(n)),[])
    """,
)

_REGEX_CORE = """
def nfa(pattern):
    edges = []
    def node():
        edges.append([])
        return len(edges)-1
    pos = 0
    def expr():
        nonlocal pos
        start, end = node(), node()
        while True:
            tail = start
            while pos < len(pattern) and pattern[pos] not in ')|':
                token = pattern[pos]
                pos += 1
                if token == '(':
                    u,v = expr()
                    pos += 1
                else:
                    u,v = node(),node()
                    edges[u].append((token,v))
                if pattern[pos:pos+1] == '*':
                    pos += 1
                    # Private split/join nodes keep a loop inside this alternative.
                    entry,exit = node(),node()
                    edges[entry].extend([(None,u),(None,exit)])
                    edges[v].extend([(None,u),(None,exit)])
                    u,v = entry,exit
                edges[tail].append((None,u))
                tail = v
            edges[tail].append((None,end))
            if pattern[pos:pos+1] != '|':
                return start,end
            pos += 1
    start,end = expr()
    return edges,start,end
"""
_REGEX = """
from core import nfa

def machine(pattern):
    edges,start,end = nfa(pattern)
    def closure(states):
        todo = list(states)
        while todo:
            for c,v in edges[todo.pop()]:
                if c is None and v not in states:
                    states.add(v)
                    todo.append(v)
        return frozenset(states)
    states = [closure({start})]
    ids = {states[0]:0}
    rows = []
    for group in states:
        row = []
        for symbol in 'ab':
            target = closure({v for u in group for c,v in edges[u] if c == symbol})
            if target not in ids:
                ids[target] = len(states)
                states.append(target)
            row.append(ids[target])
        rows.append(row)
    accept = [end in group for group in states]
    classes = list(map(int,accept))
    while True:
        signatures = {}
        refined = [signatures.setdefault((accept[i],classes[a],classes[b]),len(signatures))
                   for i,(a,b) in enumerate(rows)]
        if refined == classes:
            break
        classes = refined
    # Renumber quotient states in breadth-first alphabet order.
    rep = {label:i for i,label in enumerate(classes)}
    order = [classes[0]]
    index = {order[0]:0}
    result = []
    for label in order:
        i = rep[label]
        pair = []
        for target in rows[i]:
            child = classes[target]
            if child not in index:
                index[child] = len(order)
                order.append(child)
            pair.append(index[child])
        result.append((accept[i],*pair))
    return result

def evaluate(a,b):
    return machine(a) == machine(b)
"""
_REGEX_TASK = _task(
    "regex_nfa_equiv", "evaluate(a,b) decides language equivalence over {a,b}. Valid regexes "
    "use concatenation, |, postfix *, parentheses, and empty alternatives (epsilon). "
    "Implement Thompson construction, subset construction and minimization. api.machine(pattern) "
    "returns the reachable minimal complete DFA as [(accept_bool, a_target, b_target), ...], "
    "start state 0, BFS numbering visiting a before b.",
    ("""from core import accepts
from itertools import product

def evaluate(a,b):
    return all(accepts(a,s)==accepts(b,s) for n in range(5)
               for letters in product('ab',repeat=n) for s in [''.join(letters)])

def machine(pattern):
    return [(accepts(pattern,''),0,0)]
""","import re\ndef accepts(pattern, word):\n    return re.fullmatch(pattern,word) is not None"),
    (_REGEX,_REGEX_CORE),
    "assert not evaluate('aaaaa','bbbbb')\nassert evaluate('(a|b)*','(a*b*)*')",
    """
    from api import machine
    from itertools import product
    import random,re
    rng = random.Random(76)
    for _ in range(35):
        p,q = rng.choices(['a','b','ab','(b|)','a*','(a|b)*'],k=2)
        pattern = f'({p}|{q})*a'
        assert evaluate(pattern,f'(({p})*({q})*)*a')
        rows = machine(pattern)
        for n in range(6):
            for word in map(''.join,product('ab',repeat=n)):
                state = 0
                for c in word:
                    state = rows[state][1+(c=='b')]
                assert rows[state][0] == bool(re.fullmatch(pattern,word))
        # Each pair of states must have a distinguishing suffix.
        pairs = {(i,j) for i in range(len(rows)) for j in range(i) if rows[i][0]!=rows[j][0]}
        while True:
            grown = pairs | {(i,j) for i in range(len(rows)) for j in range(i)
                             if any(tuple(sorted((rows[i][k],rows[j][k]),reverse=True)) in pairs
                                    for k in (1,2))}
            if grown == pairs:
                break
            pairs = grown
        assert len(pairs)==len(rows)*(len(rows)-1)//2
    """,
    """
    from api import machine
    p = '(a|b)*a'+'(a|b)'*8
    assert len(machine(p)) == 512
    assert not evaluate('a'*200,'a'*201)
    """,
)

_INTERVAL = """
from core import optimum

def evaluate(events, penalty):
    jobs, snapshots, answers = {}, {}, []
    for op,*args in events:
        if op == 'add':
            key,start,end,value = args
            jobs[key] = start,end,value
        elif op == 'save':
            snapshots[args[0]] = jobs.copy()
        elif op == 'load':
            jobs = snapshots[args[0]].copy()
        else:
            answers.append(optimum(jobs,penalty))
    return answers
"""
_OPT = """
def optimum(jobs, penalty):
    rows = sorted((s,e,key,w) for key,(s,e,w) in jobs.items())
    # Store only the winning successor. Competing nonempty suffixes begin
    # with distinct IDs, so ties need only their first ID.
    scores, child = {}, {}
    for i in reversed(range(len(rows))):
        s,e,key,w = rows[i]
        gain, choice = 0,None
        for j in range(i+1,len(rows)):
            t,f,next_key,_ = rows[j]
            if t <= s or f <= e:
                continue
            net = scores[j] - penalty*max(0,e-t)
            if net > gain or (net == gain and choice is not None and next_key < rows[choice][2]):
                gain,choice = net,j
        scores[i],child[i] = w+gain,choice
    best = max([0,*scores.values()])
    i = min((i for i in scores if scores[i]==best),key=lambda i:rows[i][2]) if best else None
    path = []
    while i is not None:
        path.append(rows[i][2])
        i = child[i]
    return best,path
"""
_INTERVAL_TASK = _task(
    "interval_dp_rollback", "evaluate(events, penalty) processes ('add',id,start,end,value) "
    "(upsert), ('save',name), ('load',name) and ('query',). Named snapshots can be reused. "
    "Return one (score,list of IDs) per query. A chain has strictly increasing starts AND ends. "
    "Score sums values minus penalty times overlap length for each consecutive pair of half-open "
    "intervals. Maximize score then minimize ID sequence lexicographically, allowing empty. "
    "Use O(n²) time and O(n) auxiliary space per query.",
    (_INTERVAL.replace(".copy()",""), """
from bisect import bisect_right

def optimum(jobs, penalty):
    # Imported weighted scheduling routine for disjoint reservations.
    ordered = sorted((end,start,key,value) for key,(start,end,value) in jobs.items())
    ends = [end for end,*_ in ordered]
    best = [(0,[])]
    for i,(end,start,key,value) in enumerate(ordered):
        score,path = best[bisect_right(ends,start,0,i)]
        take = (score+value,path+[key])
        best.append(max(take,best[-1],key=lambda item:item[0]))
    return best[-1]
"""),
    (_INTERVAL,_OPT),
    """assert evaluate([('add',1,0,5,4),('save','a'),('add',2,3,6,4),('query',),
                        ('load','a'),('query',)],1) == [(6,[1,2]),(4,[1])]""",
    """
    from random import Random
    from itertools import combinations
    rng = Random(9)
    for _ in range(60):
        rows = sorted((s,s+rng.randint(1,5),i,rng.randrange(-2,8))
                      for i in range(8) for s in [rng.randrange(9)])
        choices = []
        for size in range(9):
            for sub in combinations(rows,size):
                adj = list(zip(sub,sub[1:]))
                if all(a[0]<b[0] and a[1]<b[1] for a,b in adj):
                    score = sum(row[3] for row in sub)-2*sum(max(0,a[1]-b[0]) for a,b in adj)
                    choices.append((-score,[row[2] for row in sub]))
        neg,path = min(choices)
        events = [('add',i,s,e,w) for s,e,i,w in rows]
        assert evaluate(events+[('query',)],2)==[(-neg,path)]
    events = [('add',4,0,2,3),('save','s'),('add',5,1,3,5),('save','t'),
              ('load','s'),('add',4,0,2,9),('query',),('load','t'),('query',),
              ('load','s'),('query',)]
    assert evaluate(events,1)==[(9,[4]),(7,[4,5]),(3,[4])]
    """,
    """
    n = 650
    events = [('add',n-i,i,i+1,1) for i in range(n)]
    events += [('save','s'),('add',1,0,1,-5),('load','s'),('query',)]
    assert evaluate(events,1)==[(n,list(range(n,0,-1)))]
    """,
)

# A fixed-size sliding window can use a compressed tree over blocks of W
# consecutive input positions. Rebuild once per W slides; universe <= 2W.
_QUANT = """
from core import Counts

def evaluate(values, width, ranks):
    result = []
    for base in range(0,len(ranks),width):
        block = values[base:base+2*width-1]
        keys = sorted(set(block))
        index = {v:i+1 for i,v in enumerate(keys)}
        counts = Counts(len(keys))
        for v in block[:width]:
            counts.add(index[v],1)
        for offset,k in enumerate(ranks[base:base+width]):
            if offset:
                counts.add(index[block[offset-1]],-1)
                counts.add(index[block[offset+width-1]],1)
            result.append(keys[counts.select(k)-1])
    return result
"""
_COUNTS = """
class Counts:
    def __init__(self,n):
        self.tree = [0]*(n+1)
    def add(self,i,delta):
        while i < len(self.tree):
            self.tree[i] += delta
            i += i & -i
    def select(self,k):
        pos = 0
        step = 1 << (len(self.tree).bit_length()-1)
        while step:
            child = pos+step
            if child < len(self.tree) and self.tree[child] < k:
                k -= self.tree[child]
                pos = child
            step >>= 1
        return pos+1
"""
_QUANT_TASK = _task(
    "sliding_quantile_heap","evaluate(values,width,ranks) returns the 1-based k-th smallest "
    "for each consecutive window, counting duplicates. Each window has its own rank. "
    "1 <= width <= N, len(ranks)=N-width+1. O(N log(W+1)) time and O(W) working space.",
    ("from core import select\n\ndef evaluate(values,width,ranks):\n    return [select(values[i:i+width],k) for i,k in enumerate(ranks)]",
     "def select(window,k):\n    ordered = sorted(set(window))\n    return ordered[min(k,len(ordered))-1]"),
    (_QUANT,_COUNTS),"assert evaluate([1,1,7,2],3,[2,3]) == [1,7]",
    """
    import random
    rng = random.Random(21)
    for width in range(1,64):
        vals = rng.choices(range(-10,10),k=123)
        ranks = [rng.randint(1,width) for _ in range(124-width)]
        assert evaluate(vals,width,ranks)==[sorted(vals[i:i+width])[k-1] for i,k in enumerate(ranks)]
    """,
    """
    import random
    rng = random.Random(220)
    width = 7500
    perm = list(range(width))
    rng.shuffle(perm)
    vals = perm+perm
    ranks = rng.choices(range(1,width+1),k=width+1)
    assert evaluate(vals,width,ranks)==[k-1 for k in ranks]
    """,
)

_RREF = """
from fractions import Fraction
from core import reduce_rows

def evaluate(matrix,b,n):
    rows = [[Fraction(x) for x in row]+[Fraction(y)] for row,y in zip(matrix,b)]
    pivots = reduce_rows(rows,n)
    free = [j for j in range(n) if j not in pivots]
    basis = []
    for j in free:
        vec = [Fraction(0)]*n
        vec[j] = Fraction(1)
        for i,p in enumerate(pivots):
            vec[p] = -rows[i][j]
        basis.append(vec)
    consistent = all(row[-1]==0 for row in rows[len(pivots):])
    solution = None
    if consistent:
        solution = [Fraction(0)]*n
        for i,p in enumerate(pivots):
            solution[p] = rows[i][-1]
    status = ('infinite' if free else 'unique') if consistent else 'none'
    return status,len(pivots),basis,solution
"""
_REDUCE = """
def reduce_rows(rows,n):
    pivots = []
    for j in range(n):
        i = len(pivots)
        k = next((k for k in range(i,len(rows)) if rows[k][j]),None)
        if k is None:
            continue
        rows[i],rows[k] = rows[k],rows[i]
        scale = rows[i][j]
        rows[i] = [x/scale for x in rows[i]]
        for k,row in enumerate(rows):
            if k != i and row[j]:
                rows[k] = [x-row[j]*y for x,y in zip(row,rows[i])]
        pivots.append(j)
    return pivots
"""
_RREF_TASK = _task(
    "rational_rref_solver", "evaluate(matrix,b,n) solves Ax=b with n columns, including empty "
    "systems. Entries are integers or Fraction-compatible rational strings. Return "
    "(status,rank(A),kernel_basis,solution). Status is 'none', 'unique', or 'infinite'. "
    "Use exact Fraction entries. In increasing free-column order set that coordinate to 1 "
    "and other free coordinates to 0 per basis vector. Set free coordinates to 0 in the "
    "particular solution, or return None for inconsistent systems.",
    ("""
from fractions import Fraction
from core import reduce_rows

def evaluate(matrix,b,n):
    rows = [[Fraction(x) for x in row]+[Fraction(y)] for row,y in zip(matrix,b)]
    pivots = reduce_rows(rows,n)
    if any(row[-1] for row in rows[len(pivots):]):
        return 'none',len(pivots),[],None
    values = [Fraction(0)]*n
    for i,p in enumerate(pivots):
        values[p] = rows[i][-1]
    return ('unique' if len(pivots)==n else 'infinite'),len(pivots),[],values
""",
     _REDUCE.replace("k != i and row[j]", "k > i and row[j]")),
    (_RREF,_REDUCE),"assert evaluate([[1,2],[0,1]],[5,2],2)==('unique',2,[],[1,2])",
    """
    from fractions import Fraction as F
    from random import Random
    rng = Random(49)
    for _ in range(100):
        a,b,c,d = [rng.randrange(-8,9) for _ in range(4)]
        # Build an echelon system with known kernel, then obscure it with row operations.
        rows = [[1,0,a],[0,1,b]]
        mixed = [[x+c*y for x,y in zip(*rows)],rows[1]]
        rhs = [F(1,3)+c*F(d,7),F(d,7)]
        result = evaluate(mixed,rhs,3)
        assert result == ('infinite',2,[[-a,-b,1]],[F(1,3),F(d,7),0])
        assert all(isinstance(x,F) for v in result[2]+[result[3]] for x in v)
        assert evaluate(mixed+[mixed[0]],rhs+[rhs[0]+1],3) == ('none',2,[[-a,-b,1]],None)
    """,
    """
    n = 85
    rows = [[int(i==j)+int(i+1==j)*2**54 for j in range(n)] for i in range(n)]
    assert evaluate(rows,[sum(r) for r in rows],n)==('unique',n,[],[1]*n)
    assert evaluate([],[],0)==('unique',0,[],[])
    """,
)

_ALLOC = """
from core import attempt

def evaluate(cost,edges,k):
    graph = {v:set() for v in cost}
    for a,b in edges:
        if a != b:
            graph[a].add(b)
            graph[b].add(a)
    spills = []
    while True:
        colors,failed = attempt(graph,cost,k)
        if failed is None:
            return colors,spills
        spills.append(failed)
        for u in graph.pop(failed):
            graph[u].remove(failed)
"""
_ATTEMPT = """
from fractions import Fraction

def attempt(graph,cost,k):
    active = set(graph)
    degree = {u:len(row) for u,row in graph.items()}
    stack = []
    while active:
        v = min((u for u in active if degree[u]<k),default=None)
        if v is None:
            v = min(active,key=lambda u:(Fraction(cost[u],degree[u]),u))
        stack.append(v)
        active.remove(v)
        for u in graph[v] & active:
            degree[u] -= 1
    colors = {}
    while stack:
        v = stack.pop()
        used = {colors[u] for u in graph[v] if u in colors}
        color = next((j for j in range(k) if j not in used),None)
        if color is None:
            return colors,v
        colors[v] = color
    return colors,None
"""
_ALLOC_TASK = _task(
    "register_alloc_spill","evaluate(cost,edges,k) returns (dict of vertex -> register, ordered "
    "spill list). Keys are integer IDs, costs positive integers, k>=1. Undirected duplicate "
    "edges and self edges have no effect. Simplify by removing smallest ID of current degree "
    "< k, else smallest (cost/current degree,ID), comparing exactly. Pop stack assigning lowest "
    "available register in 0..k-1. On first uncolorable pop permanently spill that vertex "
    "and restart simplification on the remaining original graph.",
    (_ALLOC, """
def attempt(graph,cost,k):
    # Greedy allocation: protect high-cost values by coloring them first.
    colors = {}
    for v in sorted(graph,key=lambda v:(-cost[v],-len(graph[v]),v)):
        used = {colors[u] for u in graph[v] if u in colors}
        register = next((c for c in range(k) if c not in used),None)
        if register is None:
            return colors,v
        colors[v] = register
    return colors,None
"""),
    (_ALLOC,_ATTEMPT),
    """assert evaluate({0:5,1:4,2:3,3:2,4:1},[(0,1),(0,2),(0,3),(0,4),(1,2)],2) == (
        {4:0,0:1,3:0,1:0},[2])""",
    """
    from random import Random
    from itertools import combinations
    rng = Random(15)
    for _ in range(70):
        n = rng.randint(3,15)
        k = rng.randrange(1,n)
        cost = {i:rng.randrange(1,10) for i in range(n)}
        edges = list(combinations(cost,2))
        order = sorted(cost,key=lambda i:(cost[i],i))
        spilled = order[:-k][::-1]
        remaining = sorted(order[-k:],reverse=True)
        assert evaluate(cost,edges[::-1]+edges,k)==({v:c for c,v in enumerate(remaining)},spilled)
    """,
    """
    n = 400
    edges = [(i,i+1) for i in range(n-1)]
    assert evaluate(dict.fromkeys(range(n),1),edges,2)==({i:(n-1-i)%2 for i in range(n)},[])
    """,
)

_DST = """
from datetime import datetime,timedelta

def utc_candidates(local):
    def sunday(month):
        first = datetime(local.year,month,1)
        return first + timedelta(days=(6-first.weekday())%7)
    spring = sunday(3)+timedelta(days=7,hours=2)
    autumn = sunday(11)+timedelta(hours=1)
    hour = timedelta(hours=1)
    if spring <= local < spring+hour:
        return []
    if autumn <= local < autumn+hour:
        return [local+4*hour,local+5*hour]
    return [local+(4 if spring+hour <= local < autumn else 5)*hour]
"""
_CRON = """
from datetime import datetime,timedelta
from core import utc_candidates

def evaluate(after,hours,minutes,weekdays,count):
    day = (after-timedelta(hours=5)).date()
    times = sorted({(h,m) for h in hours for m in minutes})
    result = []
    while len(result)<count:
        if day.weekday() in weekdays:
            batch = [utc for h,m in times
                     for utc in utc_candidates(datetime(day.year,day.month,day.day,h,m))
                     if utc > after]
            result.extend(sorted(batch))
        day += timedelta(days=1)
    return result[:count]
"""
_CRON_TASK = _task(
    "cron_dst_planner","evaluate(after,hours,minutes,weekdays,count) returns the next count "
    "strictly later naive UTC datetimes, ordered by instant. Nonempty cron field lists use "
    "local hours 0..23, minutes 0..59, and weekday Monday=0. Use post-2007 US Eastern rules "
    "throughout: UTC-5 standard, UTC-4 DST, skip 02:00..02:59 on second March Sunday, "
    "repeat 01:00..01:59 on first November Sunday. No external timezone database. Duplicate "
    "field values do not duplicate instants.",
    (_CRON.replace("result.extend(sorted(batch))","result.extend(batch)"),
     "from datetime import timedelta\ndef utc_candidates(local):\n    return [local+timedelta(hours=4 if 3<=local.month<=10 else 5)]"),
    (_CRON,_DST),
    """
    from datetime import datetime as D
    assert evaluate(D(2024,11,3,4),[1],[15],[6],2)==[D(2024,11,3,5,15),D(2024,11,3,6,15)]
    """,
    """
    from datetime import datetime as D,timedelta as T
    from random import Random
    rng = Random(29)
    for year,sm,fd in [(2023,12,5),(2024,10,3),(2025,9,2)]:
        spring,fall = D(year,3,sm,7),D(year,11,fd,6)
        for pivot in (spring,fall):
            after = pivot-T(minutes=rng.randint(60,180))
            hours = [0,1,2,3,4]
            minutes = rng.sample(range(60),15)
            matches = []
            t = after
            while len(matches)<50:
                t += T(minutes=1)
                local = t-T(hours=4 if spring<=t<fall else 5)
                if local.hour in hours and local.minute in minutes:
                    matches.append(t)
            assert evaluate(after,hours,minutes,range(7),50)==matches
    """,
    """
    from datetime import datetime as D
    values = evaluate(D(2024,1,1),[2],[30],[6],1000)
    assert len(set(values))==1000 and values==sorted(values)
    assert values[0]==D(2024,1,7,7,30) and D(2024,3,10,7,30) not in values
    """,
)

_TREE = """
def total(node):
    return node[0] if node else 0

def update(node,l,r,i,d):
    if r-l == 1:
        return (total(node)+d,None,None)
    a,b = node[1:] if node else (None,None)
    m = (l+r)//2
    if i < m:
        a = update(a,l,m,i,d)
    else:
        b = update(b,m,r,i,d)
    return total(a)+total(b),a,b

def prefix(node,l,r,end):
    if not node or end<=l:
        return 0
    if r<=end:
        return total(node)
    m = (l+r)//2
    return prefix(node[1],l,m,end)+prefix(node[2],m,r,end)

def select(node,l,r,k):
    while r-l>1:
        m = (l+r)//2
        left = total(node[1])
        if k<=left:
            node,r = node[1],m
        else:
            node,l,k = node[2],m,k-left
    return l
"""
_PERSIST = """
from bisect import bisect_left,bisect_right
from core import total,update,prefix,select

def evaluate(events):
    keys = sorted({row[2] for row in events if row[0]=='add'})
    n = len(keys)
    versions = [None]
    answers = []
    for op,v,*args in events:
        root = versions[v]
        if op=='add':
            x,d = args
            versions.append(update(root,0,n,bisect_left(keys,x),d))
        elif op=='sum':
            lo,hi = args
            answers.append(prefix(root,0,n,bisect_right(keys,hi))-prefix(root,0,n,bisect_left(keys,lo)))
        else:
            k, = args
            answers.append(keys[select(root,0,n,k)] if 1<=k<=total(root) else None)
    return answers
"""
_PERSIST_TASK = _task(
    "persistent_range_sum","evaluate(events) starts with empty version 0. ('add',base,key,delta) "
    "appends a new version branching from base. Signed integer keys, resulting multiplicities "
    "nonnegative. ('sum',v,lo,hi) counts items inclusive, lo<=hi. ('kth',v,k) returns the "
    "1-based key by multiplicity or None if invalid. Return query answers in order. Coordinate "
    "compress once and support all operations in O(log(number of distinct keys + 1)) each.",
    ("""from core import query

def evaluate(events):
    versions = [{}]
    result = []
    for op,v,*args in events:
        data = versions[v]
        if op=='add':
            x,d = args
            data[x] = data.get(x,0)+d
            versions.append(data)
        else:
            result.append(query(data,op,args))
    return result""",
     """def query(data,op,args):
    if op=='sum':
        lo,hi = args
        return sum(v for x,v in data.items() if lo<=x<=hi)
    k, = args
    values = [x for x,v in sorted(data.items()) for _ in range(v)]
    return values[k-1] if 1<=k<=len(values) else None"""),
    (_PERSIST,_TREE),
    "assert evaluate([('add',0,1,2),('add',0,-1,1),('sum',1,-1,1),('kth',2,2)])==[2,None]",
    """
    from random import Random
    rng = Random(32)
    events,states,answers = [],[[]],[]
    for _ in range(300):
        v = rng.randrange(len(states))
        old = states[v].copy()
        if old and rng.random()<.4:
            x = rng.choice(old)
            old.remove(x)
            d = -1
        else:
            x = rng.randrange(-10,11)
            old.append(x)
            d = 1
        states.append(sorted(old))
        events.append(('add',v,x,d))
        ver = rng.randrange(len(states))
        k = rng.randrange(0,8)
        events.extend([('kth',ver,k),('sum',ver,-3,5)])
        row = states[ver]
        answers.extend([row[k-1] if 1<=k<=len(row) else None,sum(-3<=x<=5 for x in row)])
    assert evaluate(events)==answers
    """,
    """
    n = 10000
    events = [('add',i,i*100003,1) for i in range(n)]
    events.extend(('kth',v,v) for v in range(1,n+1))
    assert evaluate(events)==[i*100003 for i in range(n)]
    """,
)

HARD_AGENT_TASKS = (_ROUTE_TASK,_SAT_TASK,_MVCC_TASK,_REGEX_TASK,_INTERVAL_TASK,
                    _QUANT_TASK,_RREF_TASK,_ALLOC_TASK,_CRON_TASK,_PERSIST_TASK)


@dataclass(frozen=True)
class DirectTask:
    task_id: str
    prompt: str
    entry_point: str
    reference_code: str
    hidden_test: str
    enable_thinking: bool = False


def _direct(name, spec, code, tests):
    return DirectTask(name, spec + " Return only Python code.", name, _clean(code),
                      f"from answer import {name}\n" + _test("contract",tests))


DIRECT_REGRESSION_TASKS = (
    _direct("utf8_slice","Implement utf8_slice(text,start,end). Return only Unicode code points "
            "whose entire UTF-8 encoding falls in the half-open byte range. Bounds nonnegative.",
            """
            def utf8_slice(text,start,end):
                data = text.encode()
                return data[start:end].decode('utf-8','ignore')
            ""","""
            for s in ('é🙂x中','a\\u0301',''):
                for a in range(12):
                    for b in range(12):
                        end = 0
                        kept = []
                        for c in s:
                            width = len(c.encode())
                            if a<=end and end+width<=b:
                                kept.append(c)
                            end += width
                        assert utf8_slice(s,a,b)==''.join(kept)
            """),
    _direct("json_end","Implement json_end(text,start). A valid JSON object or array begins at "
            "start in arbitrary surrounding text. Return its exclusive end, ignoring brackets "
            "and escaped quotes inside strings.",
            """
            import json
            def json_end(text,start):
                return start+json.JSONDecoder().raw_decode(text[start:])[1]
            """,r'''
            import json
            for x in ([],{},[{"a":['"]',r'\\','[}']}],{'end\\':'\\\"}', 'x':{}}):
                s = json.dumps(x)
                assert json_end('xx'+s+' more ]',2)==2+len(s)
            '''),
    _direct("round_cents","Implement round_cents(s) for a finite decimal string with at most "
            "18 significant digits, absolute value below 10**18. Return integer cents rounded "
            "to nearest, ties away from zero.",
            """
            from decimal import Decimal, ROUND_HALF_UP
            def round_cents(s):
                return int((Decimal(s)*100).to_integral_value(rounding=ROUND_HALF_UP))
            ""","""
            for s,n in [('1.005',101),('-2.675',-268),('9.994999',999),('-0.0049',0),
                        ('10000000000000.005',1000000000000001),('5e-3',1)]:
                assert round_cents(s)==n
            """),
    _direct("dfs_order","Implement dfs_order(graph,start). Return recursive DFS preorder, "
            "following adjacency list order and visiting each reachable ID once. Missing "
            "vertices are leaves. Support depth 10000.",
            """
            def dfs_order(graph,start):
                seen,order,stack = set(),[],[start]
                while stack:
                    v = stack.pop()
                    if v not in seen:
                        seen.add(v)
                        order.append(v)
                        stack.extend(reversed(graph.get(v,[])))
                return order
            ""","""
            assert dfs_order({0:[1,2,3],1:[3,0],3:[2]},0)==[0,1,3,2]
            assert dfs_order({i:[i+1] for i in range(10000)},0)==list(range(10001))
            assert dfs_order({},'x')==['x']
            """),
    _direct("merge_bounds","Implement merge_bounds(rows) returning sorted disjoint union as "
            "(lo,hi,left_closed,right_closed) tuples. lo<hi. At touching endpoints merge if "
            "either interval includes the point. Preserve both endpoint flags.",
            """
            def merge_bounds(rows):
                out = []
                for a,b,l,r in sorted(rows,key=lambda x:(x[0],not x[2])):
                    if out:
                        x,y,p,q = out[-1]
                        if a<y or a==y and (l or q):
                            out[-1] = (x,max(b,y),p,r if b>y else q or (b==y and r))
                            continue
                    out.append((a,b,l,r))
                return out
            ""","""
            from itertools import product
            for l,r in product((False,True),repeat=2):
                rows = [(0,2,False,r),(2,4,l,False)]
                assert merge_bounds(rows[::-1])==([(0,4,False,False)] if l or r else rows)
            assert merge_bounds([(1,4,False,True),(0,4,True,False),(0,1,False,False)])==[(0,4,True,True)]
            assert merge_bounds([])==[]
            """),
    _direct("ratio_sort","Implement ratio_sort(pairs) returning original integer (numerator,"
            "denominator) tuples sorted stably by exact rational value. Denominators can be negative.",
            """
            from fractions import Fraction
            def ratio_sort(pairs):
                return sorted(pairs,key=lambda p:Fraction(*p))
            ""","""
            big = 2**100
            rows = [(1,1),(big+1,big),(3,-2),(-2,-2),(big-1,big),(-6,4)]
            assert ratio_sort(rows)==[rows[i] for i in (2,5,4,0,3,1)]
            assert ratio_sort([])==[]
            """),
    _direct("balanced","Implement balanced(s) for (), [] and {}. Backslash escapes exactly "
            "the next character (including backslash). Ignore other text and trailing backslash.",
            r"""
            def balanced(s):
                need = []
                closed = dict(zip('([{',')]}'))
                escaped = False
                for c in s:
                    if escaped:
                        escaped = False
                    elif c == '\\':
                        escaped = True
                    elif c in closed:
                        need.append(closed[c])
                    elif c in ')]}' and (not need or need.pop()!=c):
                        return False
                return not need
            """,r"""
            for s in ('',r'[\]]',r'\\()',r'\{', 'a\\', '([{}])'):
                assert balanced(s) is True
            for s in ('([)]',r'\\]',r'(\)',']','{{'):
                assert balanced(s) is False
            """),
    _direct("histogram","Implement histogram(heights), largest rectangular area in unit-width "
            "nonnegative histogram, O(n) time, empty area zero.",
            """
            def histogram(heights):
                best,stack = 0,[]
                for i,h in enumerate([*heights,0]):
                    start = i
                    while stack and stack[-1][1] >= h:
                        start,old = stack.pop()
                        best = max(best,old*(i-start))
                    stack.append((start,h))
                return best
            ""","""
            from itertools import product
            for row in product(range(4),repeat=5):
                assert histogram(row)==max(min(row[i:j])*(j-i) for i in range(5) for j in range(i+1,6))
            assert histogram([])==0
            assert histogram(list(range(10000)))==25000000
            """),
)


def _response_code(text):
    # Ignore reasoning only when the model emitted an explicit closing tag.
    answer = text.strip()
    if answer.startswith("<think>") and "</think>" in answer:
        answer = answer.split("</think>",1)[1].strip()
    blocks = re.findall(r"^[ \t]*(`{3}|~~~)(?:python|py)?[ \t]*\r?\n(.*?)^[ \t]*\1[ \t]*\r?$",
                        answer,re.MULTILINE|re.DOTALL|re.IGNORECASE)
    return blocks[-1][1] if blocks else answer


def grade_direct_response(task, response_text):
    """Return a boolean score for one completion using the realistic pytest worker."""
    code = _response_code(response_text)
    try:
        tree = ast.parse(code)
        if not any(isinstance(n,ast.FunctionDef) and n.name==task.entry_point for n in tree.body):
            return False
        result = _run_real_pytest({"src/answer.py":code},{HIDDEN:task.hidden_test},timeout_s=5)
    except (SyntaxError,ValueError,TimeoutExpired):
        return False
    return result.all_passed(1)


def verify_hard_benchmark_integrity():
    """Exercise red/green agent checkouts and both sides of each direct guard."""
    if (len(HARD_AGENT_TASKS) != 10 or len({t.family for t in HARD_AGENT_TASKS}) != 10
            or len(DIRECT_REGRESSION_TASKS) != 8
            or len({t.task_id for t in DIRECT_REGRESSION_TASKS}) != 8):
        raise AssertionError("benchmark manifest changed")
    jobs = []
    specs = []
    for task in HARD_AGENT_TASKS:
        src = _source(task.files)
        public = {PUBLIC: task.files[PUBLIC]}
        jobs.append((src, public))
        specs.append(("red", task.task_id, task.public_test_count, None))
        jobs.append(({**src, **task.reference_edits}, {**public, HIDDEN: task.hidden_test}))
        specs.append(("green", task.task_id, task.public_test_count + task.hidden_test_count, 2.0))
    for task in DIRECT_REGRESSION_TASKS:
        jobs.append(({"src/answer.py": _response_code(task.reference_code)}, {HIDDEN: task.hidden_test}))
        specs.append(("direct_pass", task.task_id, 1, 5.0))
        jobs.append(({"src/answer.py": f"def {task.entry_point}(*args): pass"}, {HIDDEN: task.hidden_test}))
        specs.append(("direct_fail", task.task_id, 1, 5.0))

    for (kind, task_id, count, limit_s), (res, elapsed_s) in zip(specs, _run_pytest_warm_batch(jobs)):
        if limit_s is not None and elapsed_s > limit_s:
            raise AssertionError(f"{task_id} ({kind}) exceeded {limit_s}s: {elapsed_s:.2f}s")
        if kind == "red" and not res.assertion_failure(count):
            raise AssertionError(f"{task_id} starter: {res.output}")
        if kind in ("green", "direct_pass") and not res.all_passed(count):
            raise AssertionError(f"{task_id} {kind}: {res.output}")
        if kind == "direct_fail" and res.all_passed(count):
            raise AssertionError(f"{task_id}: accepted empty implementation")
    return {"integrity_passed": True, "hard_tasks": len(HARD_AGENT_TASKS),
            "direct_tasks": len(DIRECT_REGRESSION_TASKS), "pytest_runs": len(jobs)}
