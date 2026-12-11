"""CrossOracle12 independent repair repositories."""
from .bench_realistic import PUBLIC, RealisticTask


def _task(name, args, spec, reference, mutations, public, hidden):
    api = f"from core import solve\n\ndef evaluate({args}):\n    return solve({', '.join(a.split('=')[0] for a in args.split(', '))})\n"
    starter = reference
    for original, broken in mutations:
        assert original in starter
        starter = starter.replace(original, broken, 1)
    imports = "from api import evaluate\n\n"
    return RealisticTask(
        task_id=name, family=name[6:], prompt="Repair evaluate according to docs/spec.md.",
        files={"docs/spec.md": f"# evaluate({args})\n\n{spec}\n",
               "src/core.py": starter, "src/api.py": api, PUBLIC: imports + public + "\n"},
        hidden_test=imports + hidden + "\n",
        reference_edits={"src/core.py": reference, "src/api.py": api},
        public_test_count=2, hidden_test_count=3, split="cross_oracle12",
        final_evaluation_excluded=False,
    )


CROSS_ORACLE12_TASKS: tuple[RealisticTask, ...] = (
    _task(
        'co_01_min_cost_max_flow', 'n, edges, s, t',
        """Vertices are 0..n-1, s != t. Each directed edge (u,v,capacity,cost) has nonnegative integer
capacity and signed integer unit cost. Return (maximum flow, minimum total cost at that flow),
using only source-reachable edges. Before augmenting, raise ValueError for any negative-cost
cycle reachable from s through positive capacities, even if t is unreachable. Parallel edges are
distinct.""",
        r"""def solve(n, edges, s, t):
    arcs = []
    for u,v,k,c in edges:
        arcs.extend(([u,v,k,c], [v,u,0,-c]))
    flow = cost = 0
    while True:
        d = [None]*n
        d[s] = 0
        pred = {}
        for step in range(n):
            changed = False
            for i,(u,v,k,c) in enumerate(arcs):
                if k and d[u] is not None and (d[v] is None or d[u]+c < d[v]):
                    d[v] = d[u]+c
                    pred[v] = i
                    changed = True
            if not changed:
                break
            if step == n-1:
                raise ValueError("negative cycle")
        if d[t] is None:
            return flow,cost
        path = []
        v = t
        while v != s:
            i = pred[v]
            path.append(i)
            v = arcs[i][0]
        amount = min(arcs[i][2] for i in path)
        for i in path:
            arcs[i][2] -= amount
            arcs[i^1][2] += amount
        flow += amount
        cost += amount*d[t]
""",
        [['amount*d[t]', 'd[t]'], ['0,-c', '0,c']],
        r"""def test_case_1():
    assert evaluate(2,[(0,1,3,2)],0,1)==(3,6)

def test_case_2():
    assert evaluate(2,[(0,1,2,-3),(0,1,2,4)],0,1)==(4,2)""",
        r"""def test_case_3():
    try: evaluate(3,[(0,1,1,0),(1,1,1,-1)],0,2)
    except ValueError: return
    assert False

def test_case_4():
    assert evaluate(4,[(1,1,1,-2),(0,1,0,0)],0,3)==(0,0)

def test_case_5():
    assert evaluate(6,[(0,1,1,0),(0,2,1,0),(1,3,1,-3),(1,4,1,-2),(2,3,1,-2),(3,5,1,0),(4,5,1,0)],0,5)==(2,-4)""",
    ),
    _task(
        'co_02_blossom_general_matching', 'n, edges',
        """Undirected vertices 0..n-1. Ignore loops and repeated edges. Return (size, pairs), where pairs
is a list of vertex pairs forming any maximum matching. Either orientation and any order are
valid.""",
        r"""from collections import deque

def solve(n, edges):
    graph = [set() for _ in range(n)]
    for u,v in edges:
        if u != v:
            graph[u].add(v)
            graph[v].add(u)
    mate = [-1]*n
    def augment(root):
        base = list(range(n))
        parent = [-1]*n
        seen = {root}
        queue = deque([root])
        def ancestors(v):
            while True:
                v = base[v]
                yield v
                if mate[v] < 0: break
                v = parent[mate[v]]
        def mark(v, child, common, contracted):
            while base[v] != common:
                contracted.update((base[v],base[mate[v]]))
                parent[v] = child
                child = mate[v]
                v = parent[child]
        while queue:
            u = queue.popleft()
            for v in graph[u]:
                if base[u]==base[v] or mate[u]==v: continue
                if v in seen:
                    chain = set(ancestors(u))
                    common = next(x for x in ancestors(v) if x in chain)
                    contracted = set()
                    mark(u,v,common,contracted)
                    mark(v,u,common,contracted)
                    for x in range(n):
                        if base[x] in contracted:
                            base[x] = common
                            if x not in seen:
                                seen.add(x)
                                queue.append(x)
                elif parent[v]<0:
                    parent[v] = u
                    if mate[v]<0:
                        while v>=0:
                            p = parent[v]
                            nxt = mate[p]
                            mate[p],mate[v] = v,p
                            v = nxt
                        return
                    seen.add(mate[v])
                    queue.append(mate[v])
    for root in range(n):
        if mate[root]<0: augment(root)
    pairs = [(u,v) for u,v in enumerate(mate) if u<v]
    return len(pairs),pairs
""",
        [['range(n):\n        if mate', 'range(min(n,1)):\n        if mate'], ['queue.append(mate[v])', 'continue']],
        r"""def test_case_1():
    assert evaluate(4,[(0,1),(2,3)])[0]==2

def test_case_2():
    assert evaluate(5,[(1,2),(2,3),(3,1),(3,4)])[0]==2""",
        r"""def test_case_3():
    assert evaluate(1,[(0,0)]*50)==(0,[])

def test_case_4():
    edges=[(i,(i+1)%7) for i in range(7)]+[(1,4),(4,7),(1,7),(7,8),(8,9)]
    k,p=evaluate(10,edges*2)
    assert k==len(p)==5 and len({i for pair in p for i in pair})==10 and all((u,v) in edges or (v,u) in edges for u,v in p)

def test_case_5():
    edges=[(i,j) for i in range(51) for j in range(i)]
    k,p=evaluate(51,edges)
    assert k==len(p)==25 and len({x for pair in p for x in pair})==50""",
    ),
    _task(
        'co_03_myers_diff_3way_merge', 'base, ours, theirs',
        """Inputs and output are lists of newline-free line strings. For each side use a shortest
insert/delete edit script from base. Scan forward: match equal heads immediately, otherwise
delete if deletion permits a shortest completion (including ties), else insert. Each maximal run
of nonmatches becomes a base half-open replacement. Group edits transitively when consumed
intervals intersect, two insertions share a position, or an insertion lies strictly inside a
consumed interval. Process groups in base order, insertion before replacement at the same start.
Render each side over the group's bounding span with unchanged base between edits. Single-sided
groups use that side. Identical renderings appear once. Otherwise emit lines <<<<<<< OURS, ours
rendering, =======, theirs rendering, >>>>>>> THEIRS. Copy untouched base lines.""",
        r"""def changes(a,b,side):
    n,m=len(a),len(b)
    d=[[0]*(m+1) for _ in range(n+1)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            d[i][j]=1+d[i+1][j+1] if a[i]==b[j] else max(d[i+1][j],d[i][j+1])
    i=j=0
    while i<n or j<m:
        if i<n and j<m and a[i]==b[j]:
            i+=1
            j+=1
            continue
        x,y=i,j
        while (i<n or j<m) and not (i<n and j<m and a[i]==b[j]):
            if i<n and (j==m or d[i+1][j]>=d[i][j+1]): i+=1
            else: j+=1
        yield x,i,side,b[y:j]

def solve(base, ours, theirs):
    edits=sorted([*changes(base,ours,0),*changes(base,theirs,1)])
    groups=[]
    for x,y,s,r in edits:
        if groups and (x<end or x==y==end==groups[-1][0][0]):
            groups[-1].append((x,y,s,r))
            end=max(end,y)
        else:
            groups.append([(x,y,s,r)])
            end=y
    out=[]
    pos=0
    for g in groups:
        start=g[0][0]
        end=max(e[1] for e in g)
        out+=base[pos:start]
        rendered=[]
        for side in (0,1):
            lines=[]
            cursor=start
            for x,y,s,r in g:
                if side==s:
                    lines+=base[cursor:x]+r
                    cursor=y
            rendered.append(lines+base[cursor:end])
        a,b=rendered
        if all(e[2]==0 for e in g) or a==b: out+=a
        elif all(e[2]==1 for e in g): out+=b
        else: out+=['<<<<<<< OURS']+a+['=======']+b+['>>>>>>> THEIRS']
        pos=end
    return out+base[pos:]
""",
        [['x<end', 'x<=end'], [' or a==b', '']],
        r"""def test_case_1():
    assert evaluate(['a'],['x'],['x'])==['x']

def test_case_2():
    assert evaluate(['a','b'],['x','b'],['a','y'])==['x','y']""",
        r"""def test_case_3():
    assert evaluate([],['x'],['y'])==['<<<<<<< OURS','x','=======','y','>>>>>>> THEIRS']

def test_case_4():
    assert evaluate(list('abc'),[],list('axbc'))==['<<<<<<< OURS','=======',*'axbc','>>>>>>> THEIRS']

def test_case_5():
    assert evaluate(list('aa'),['a'],list('xaa'))==list('xa')""",
    ),
    _task(
        'co_04_utf8_streaming_decoder', 'chunks',
        """Return one str for the concatenation of the bytes chunks. Decode RFC 3629 UTF-8, replacing each
maximal subpart with one U+FFFD. At each invalid position consume the longest nonempty prefix
that could begin a valid scalar encoding, or one byte if no such prefix exists. Apply this also
at EOF. Chunk boundaries and empty chunks have no effect. Preserve BOM and all valid scalar
values.""",
        r"""import codecs

def solve(chunks):
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    pieces = []
    for chunk in chunks:
        pieces.append(decoder.decode(chunk, final=False))
    pieces.append(decoder.decode(b'', final=True))
    return ''.join(pieces)
""",
        [['chunk, final=False', 'chunk, final=True'], ["return ''.join(pieces)", "return ''.join(pieces).lstrip('\\ufeff')"]],
        r"""def test_case_1():
    assert evaluate([b'\xc2',b'\xa2'])=='¢'

def test_case_2():
    assert evaluate([bytes.fromhex('efbbbf')])=='\ufeff'""",
        r"""def test_case_3():
    assert evaluate([bytes.fromhex('eda080 f4908080 c080')])=='�'*9

def test_case_4():
    assert evaluate([bytes.fromhex('e282'),b'',b'A',bytes.fromhex('f09f')])=='�A�'

def test_case_5():
    s='\x00\u0800\U0010ffff'*500
    assert evaluate([bytes([b]) for b in s.encode()])==s""",
    ),
    _task(
        'co_05_ieee754_exact_round', 'decimal, p=53, e=11',
        """Input is a signed or unsigned finite decimal literal with optional decimal point and optional
decimal exponent. Integers p>=2 and e>=2 specify significand precision including hidden bit and
exponent width. Return the unsigned integer encoding (sign, biased exponent, p-1 fraction bits),
bias 2**(e-1)-1. Use IEEE nearest ties-to-even including gradual underflow, carry into normal
range, and overflow at the midpoint to the next power of two beyond maximum finite. Preserve
sign for zero and infinity.""",
        r"""from fractions import Fraction

def solve(decimal, p=53, e=11):
    x=abs(Fraction(decimal))
    sign=int(decimal.startswith('-'))<<(p+e-1)
    if not x: return sign
    bias=(1<<(e-1))-1
    top=x.numerator.bit_length()-x.denominator.bit_length()
    if x<Fraction(2)**top: top-=1
    exp=max(top,1-bias)
    q=round(x/Fraction(2)**(exp-p+1))
    if q==1<<p:
        q//=2
        exp+=1
    if exp>bias: return sign|(((1<<e)-1)<<(p-1))
    if q<1<<(p-1): return sign|q
    return sign|((exp+bias)<<(p-1))|(q-(1<<(p-1)))
""",
        [['if not x: return sign', 'if not x: return 0'], ['round(x/Fraction(2)**(exp-p+1))', 'int(x/Fraction(2)**(exp-p+1)+Fraction(1,2))']],
        r"""def test_case_1():
    assert evaluate('-0.0')==1<<63

def test_case_2():
    assert evaluate('1.125',3,3)==12""",
        r"""def test_case_3():
    assert [evaluate(x,3,3) for x in ['0.03125','0.09375','0.21875']]==[0,2,4]

def test_case_4():
    assert [evaluate(x,3,3) for x in ['13','14','15','-15']]==[26,27,28,60]

def test_case_5():
    assert evaluate('1.00000000000000011102230246251565404236316680908203125')==0x3ff0000000000000""",
    ),
    _task(
        'co_06_datalog_stratified_eval', 'facts, rules',
        """facts maps predicate names to lists of ground tuples of strings. Each rule is (head, positives,
negatives), head and each body atom (predicate, terms). Terms starting '?' are variables and all
variables occur in positives. Other terms are literal strings. Consistent arities guaranteed.
Compute the least set of facts closed under each stratum in ascending order. Positive atoms must
match under a common substitution and negative atoms must be absent. Every negative dependency
must point strictly downward and positive dependencies may stay in the same stratum. Raise
ValueError if impossible, even for empty relations. Return dict for every mentioned predicate
mapping to sorted lists of distinct tuples.""",
        r"""def solve(facts, rules):
    rel={k:set(map(tuple,v)) for k,v in facts.items()}
    deps=[]
    for (h,_),pos,neg in rules:
        rel.setdefault(h,set())
        for weight,atoms in enumerate((pos,neg)):
            for p,_ in atoms:
                rel.setdefault(p,set())
                deps.append((h,p,weight))
    levels=dict.fromkeys(rel,0)
    for _ in rel:
        for h,p,w in deps: levels[h]=max(levels[h],levels[p]+w)
    if any(levels[h]<levels[p]+w for h,p,w in deps): raise ValueError("negation cycle")
    def row(terms,env):
        return tuple(env[t] if t.startswith('?') else t for t in terms)
    for level in sorted(set(levels.values())):
        changed=True
        while changed:
            changed=False
            for (h,terms),pos,neg in rules:
                if levels[h]!=level: continue
                bindings=[{}]
                for p,pattern in pos:
                    matches=[]
                    for env in bindings:
                        for values in rel[p]:
                            copy=env.copy()
                            for t,v in zip(pattern,values):
                                if (copy.setdefault(t,v) if t.startswith('?') else t)!=v: break
                            else: matches.append(copy)
                    bindings=matches
                for env in bindings:
                    if any(row(ts,env) in rel[p] for p,ts in neg): continue
                    value=row(terms,env)
                    if value not in rel[h]:
                        changed=True
                        rel[h].add(value)
    return {p:sorted(rows) for p,rows in rel.items()}
""",
        [['!=v: break', "!=v and not t.startswith('?'): break"], ['in rel[p] for p,ts in neg', 'not in rel[p] for p,ts in neg']],
        r"""def test_case_1():
    assert evaluate({'a':[('x','y')]},[(('b',['?x']),[('a',['?x','?x'])],[])])['b']==[]

def test_case_2():
    assert evaluate({},[(('b',['x']),[],[('a',['x'])])])['b']==[('x',)]""",
        r"""def test_case_3():
    try: evaluate({},[(('b',[]),[],[('a',[])]),(('a',[]),[('b',[])],[])])
    except ValueError: return
    assert False

def test_case_4():
    r=[(('p',['?x','?z']),[('p',['?x','?y']),('p',['?y','?z'])],[])]
    assert len(evaluate({'p':[(str(i),str(i+1)) for i in range(9)]},r)['p'])==45

def test_case_5():
    assert evaluate({'q':[('a',),('a',)]},[(('yes',[]),[],[('no',[])]),(('no',[]),[('q',['a'])],[])])=={'q':[('a',)],'no':[()],'yes':[]}""",
    ),
    _task(
        'co_07_hindley_milner_infer', 'expr',
        """Expressions are Python int or bool literals or tagged tuples ('var',name), ('lam',name,body),
('app',fn,arg), ('let',name,value,body), ('pair',left,right), ('if',condition,yes,no). Infer
principal HM type with lexical shadowing, monomorphic lambda parameters and nonrecursive
polymorphic let (generalize only variables free outside the environment). if requires bool and
unifiable branches. Raise ValueError on unbound name, incompatible types or infinite type.
Return string using int, bool, (X -> Y), (X * Y); name remaining distinct variables by first
left-to-right occurrence a..z, aa..az, ba.. .""",
        r"""from itertools import count

def solve(expr):
    fresh=count().__next__
    sub={}
    def norm(t):
        if type(t)==int and t in sub: return norm(sub[t])
        if isinstance(t,tuple): return (t[0],norm(t[1]),norm(t[2]))
        return t
    def vars(t):
        if type(t)==int: return {t}
        if isinstance(t,tuple): return vars(t[1])|vars(t[2])
        return set()
    def unify(a,b):
        a,b=norm(a),norm(b)
        if a==b: return
        if type(a)!=int and type(b)==int: a,b=b,a
        if type(a)==int:
            if a in vars(b): raise ValueError("infinite")
            sub[a]=b
        elif isinstance(a,tuple) and isinstance(b,tuple) and a[0]==b[0]:
            unify(a[1],b[1])
            unify(a[2],b[2])
        else: raise ValueError("mismatch")
    def infer(e,env):
        if type(e)==bool: return 'bool'
        if type(e)==int: return 'int'
        op,*v=e
        if op=='var':
            if v[0] not in env: raise ValueError("unbound")
            t,qs=env[v[0]]
            m={q:fresh() for q in qs}
            def inst(x):
                if isinstance(x,tuple): return (x[0],inst(x[1]),inst(x[2]))
                return m.get(x,x)
            return inst(t)
        if op=='lam':
            x=fresh()
            return ('->',x,infer(v[1],{**env,v[0]:(x,set())}))
        if op=='let':
            t=norm(infer(v[1],env))
            free=set()
            for x,q in env.values(): free.update(vars(norm(x))-q)
            return infer(v[2],{**env,v[0]:(t,vars(t)-free)})
        if op=='pair': return ('*',infer(v[0],env),infer(v[1],env))
        if op=='app':
            f=infer(v[0],env)
            x=fresh()
            unify(f,('->',infer(v[1],env),x))
            return x
        unify(infer(v[0],env),'bool')
        t=infer(v[1],env)
        unify(t,infer(v[2],env))
        return t
    names={}
    def show(t):
        if isinstance(t,tuple): return '('+show(t[1])+' '+t[0]+' '+show(t[2])+')'
        if type(t)!=int: return t
        if t not in names:
            i=len(names)+1
            s=''
            while i:
                i,r=divmod(i-1,26)
                s=chr(97+r)+s
            names[t]=s
        return names[t]
    return show(norm(infer(expr,{})))
""",
        [["return 'bool'", "return 'int'"], ['return show(norm(infer(expr,{})))', 'return show(infer(expr,{}))']],
        r"""def test_case_1():
    assert evaluate(True)=='bool'

def test_case_2():
    assert evaluate(('app',('lam','x',('var','x')),3))=='int'""",
        r"""def test_case_3():
    v=('var','f'); app=lambda x: ('app',v,x)
    assert evaluate(('let','f',('lam','x',('var','x')),('pair',app(1),app(True))))=='(int * bool)'

def test_case_4():
    for e in [('var','z'),('if',1,2,3),('lam','x',('app',('var','x'),('var','x')))]:
        try: evaluate(e)
        except ValueError: continue
        assert False

def test_case_5():
    x=('var','x'); y=('var','y')
    assert evaluate(('lam','x',('lam','y',('pair',y,x))))=='(a -> (b -> (b * a)))'""",
    ),
    _task(
        'co_08_paxos_single_decree', 'n, events',
        """Acceptors 0..n-1, quorum floor(n/2)+1. Return (outbox, chosen), outbox a chronological list of
tuples and chosen first learned string or None. Events deliver individual messages, no implicit
delivery. ('start',b,value) registers unique nonnegative ballot once and emits ('prepare',b,i)
for increasing i. Repeated start ignored. All other events reference started ballots and replies
are authentic copies of emitted messages, deliverable repeatedly or out of order. Prepare with
b>=promise updates promise and emits ('promise',b,i,last_ballot,last_value), initially -1,None.
First promise per i per b counts. At first quorum emit ('accept',b,i,value) for all i in order,
adopting highest reported accepted ballot or starter value if none. Accept with b>=promise
stores ballot/value and updates promise, emits ('accepted',b,i,value). Learner counts distinct i
per ballot/value, chooses on first quorum. Ignored messages emit nothing.""",
        r"""def solve(n, events):
    out=[]
    ballots={}
    promise=[-1]*n
    last=[(-1,None)]*n
    votes={}
    chosen=None
    quorum=n//2+1
    for kind,b,*args in events:
        if kind=='start':
            if b in ballots: continue
            ballots[b]=(args[0],{})
            out.extend(('prepare',b,i) for i in range(n))
            continue
        i,*data=args
        if kind=='prepare' and b>=promise[i]:
            promise[i]=b
            out.append(('promise',b,i,*last[i]))
        elif kind=='promise':
            value,replies=ballots[b]
            if i in replies: continue
            replies[i]=tuple(data)
            if len(replies)==quorum:
                top,old=max(replies.values())
                out.extend(('accept',b,j,old if top>=0 else value) for j in range(n))
        elif kind=='accept' and b>=promise[i]:
            promise[i]=b
            last[i]=(b,data[0])
            out.append(('accepted',b,i,data[0]))
        elif kind=='accepted':
            voters=votes.setdefault((b,data[0]),set())
            voters.add(i)
            if len(voters)>=quorum and chosen is None: chosen=data[0]
    return out,chosen
""",
        [['b>=promise[i]', 'b>promise[i]'], ['n//2+1', '(n+1)//2'], ['old if top>=0 else value', 'value']],
        r"""def test_case_1():
    s=('start',1,'x'); p=('prepare',1,0)
    assert evaluate(1,[s,p,p])[0][-2:]==[('promise',1,0,-1,None)]*2

def test_case_2():
    assert len(evaluate(2,[('start',1,'x'),('prepare',1,0),('promise',1,0,-1,None)])[0])==3""",
        r"""def test_case_3():
    events=[('start',1,'x'),('prepare',1,0),('promise',1,0,-1,None),('accept',1,0,'x'),('accepted',1,0,'x'),('start',2,'y'),('prepare',2,0),('promise',2,0,1,'x')]
    out,c=evaluate(1,events)
    assert c=='x' and out[-1]==('accept',2,0,'x')

def test_case_4():
    s=('start',0,''); p=('prepare',0,0); q=('promise',0,0,-1,None)
    assert evaluate(3,[s,s,p,q,q])==([('prepare',0,i) for i in range(3)]+[q],None)

def test_case_5():
    events=[('start',1,'x'),('start',3,'y'),('prepare',3,1),('prepare',1,1)]
    assert len(evaluate(3,events)[0])==7""",
    ),
    _task(
        'co_09_lww_element_set_crdt', 'n, bias, events',
        """Return list of snapshots for ('snap',replica) events. Snapshot is sorted list of visible string
keys. All n replicas start empty. ('add' or 'remove',replica,key,signed_integer_timestamp)
retains maximum timestamp separately per key and operation. ('sync',destination,source) copies
source evidence into destination using componentwise maximum; source unchanged. Missing
timestamp is below every integer. Present iff add exists and exceeds remove, or both equal and
bias is 'add_wins' (other bias 'remove_wins'). Snapshots are independent.""",
        r"""def solve(n, bias, events):
    states=[{} for _ in range(n)]
    result=[]
    for op,i,*args in events:
        state=states[i]
        if op=='snap':
            visible=[]
            for (k,kind),ts in state.items():
                other=state.get((k,'remove'))
                if kind=='add' and (other is None or ts>other or ts==other and bias=='add_wins'):
                    visible.append(k)
            result.append(sorted(visible))
        else:
            if op=='sync': incoming=states[args[0]].items()
            else: incoming=[((args[0],op),args[1])]
            for key,ts in incoming:
                state[key]=max(state.get(key,ts),ts)
    return result
""",
        [["ts==other and bias=='add_wins'", 'ts==other'], ['max(state.get(key,ts),ts)', 'ts']],
        r"""def test_case_1():
    assert evaluate(1,'remove_wins',[('add',0,'k',0),('remove',0,'k',0),('snap',0)])==[[]]

def test_case_2():
    assert evaluate(1,'add_wins',[('add',0,'k',4),('add',0,'k',1),('remove',0,'k',2),('snap',0)])==[['k']]""",
        r"""def test_case_3():
    assert evaluate(2,'add_wins',[('add',1,'k',-5),('sync',0,1),('remove',0,'k',-5),('snap',0),('snap',1)])==[['k'],['k']]

def test_case_4():
    events=[('remove',1,'b',3),('sync',2,1),('sync',0,2),('add',0,'b',2),('snap',0)]
    assert evaluate(3,'add_wins',events)==[[]]

def test_case_5():
    events=[('add',0,str(i),-1) for i in range(60)]
    assert evaluate(2,'remove_wins',events+[('sync',1,0)]*20+[('snap',1)])==[sorted(map(str,range(60)))]""",
    ),
    _task(
        'co_10_sql_window_frames', 'rows, desc, null_first, mode, lo, hi, fn',
        """rows are (partition_string, integer_or_None_order_key, integer_or_None_value). Return list
aligned to original rows. Sort each partition by key ascending unless desc, put nulls first iff
null_first, preserve input order among equal keys. Peer means equal key including null. RANK is
1+number strictly before peer group; DENSE_RANK is 1+number of earlier groups. For other
functions use inclusive frame. lo=None means unbounded preceding, hi=None unbounded following.
Integer offsets signed (negative preceding, zero current, positive following). ROWS compares
candidate index minus current index against bounds. RANGE with both keys numeric compares
candidate minus current (negate for DESC); two nulls have distance zero; one null has distance
+/-infinity according to sorted order. Empty frames allowed. COUNT counts nonnull values; SUM,
AVG (float), MIN, MAX ignore nulls and return None for no values. All other numeric results
integers.""",
        r"""def solve(rows, desc, null_first, mode, lo, hi, fn):
    groups={}
    for i,(p,k,v) in enumerate(rows): groups.setdefault(p,[]).append((i,k,v))
    out=[None]*len(rows)
    for group in groups.values():
        group.sort(key=lambda r: ((r[1] is None)!=null_first, (-1 if desc else 1)*(r[1] or 0)))
        keys=[r[1] for r in group]
        for j,(idx,k,_) in enumerate(group):
            if fn=='RANK': out[idx]=1+keys.index(k); continue
            if fn=='DENSE_RANK': out[idx]=1+len(set(keys[:keys.index(k)])); continue
            vals=[]
            for h,(_,other,v) in enumerate(group):
                d=h-j
                if mode=='RANGE':
                    if k==other: d=0
                    elif k is None or other is None: d=float('inf') if h>j else -float('inf')
                    else: d=(other-k)*(-1 if desc else 1)
                if v is not None and (lo is None or d>=lo) and (hi is None or d<=hi): vals.append(v)
            if fn=='COUNT': out[idx]=len(vals)
            elif vals:
                out[idx]={'SUM':sum,'AVG':lambda a:sum(a)/len(a),'MIN':min,'MAX':max}[fn](vals)
    return out
""",
        [['1+keys.index(k)', '1+j'], ['if k==other: d=0', 'if k==other: d=h-j'], ['(other-k)*(-1 if desc else 1)', 'other-k']],
        r"""def test_case_1():
    r=[('p',1,2)]*2
    assert evaluate(r,False,True,'ROWS',0,0,'RANK')==[1,1]

def test_case_2():
    r=[('p',1,2)]*2
    assert evaluate(r,False,True,'RANGE',0,0,'SUM')==[4,4]""",
        r"""def test_case_3():
    r=[('a',None,4),('a',3,None),('a',2,5),('b',3,9)]
    assert evaluate(r,True,False,'RANGE',0,1,'AVG')==[4.,5.,5.,9.]

def test_case_4():
    r=[('a',None,None),('a',None,2),('a',1,3)]
    assert evaluate(r,True,True,'RANGE',None,0,'COUNT')==[1,1,2]
    assert evaluate(r,True,True,'ROWS',0,0,'DENSE_RANK')==[1,1,2]

def test_case_5():
    r=[('a',2,4),('a',1,8)]
    for f in ['MIN','MAX','SUM','AVG']: assert evaluate(r,False,False,'ROWS',1,None,f)==[None,4]""",
    ),
    _task(
        'co_11_tar_ustar_codec', 'mode, data',
        """Encode mode takes ordered (ASCII relative POSIX path, bytes payload) pairs and returns bytes.
Regular files only. Reject empty paths, leading slash, NUL, or any '..' component. Name field
100 bytes; longer paths split at rightmost slash allowing nonempty name <=100 and prefix <=155,
else ValueError. Canonical header: NUL-pad text, mode 0644, uid/gid/mtime zero, size payload
length, numeric fields zero-padded octal plus NUL. Type '0', magic ustar NUL, version 00, all
other bytes zero. Checksum sum unsigned bytes treating checksum as eight spaces, encoded six
octal digits NUL space. Zero-pad data to 512 then append exactly two zero blocks after final
entry. Decode mode returns ordered list of (path,bytes); accepts exactly these canonical
encodings (including duplicates); malformed input, noncanonical header/padding, unsafe path,
truncation or trailing bytes raise ValueError.""",
        r"""def header(path,size):
    if not path or path.startswith('/') or '..' in path.split('/') or '\0' in path: raise ValueError("path")
    name=path.encode('ascii')
    prefix=b''
    if len(name)>100:
        cuts=[i for i,b in enumerate(name) if b==47 and 0<i<=155 and 0<len(name)-i-1<=100]
        if not cuts: raise ValueError("long path")
        i=cuts[-1]
        prefix,name=name[:i],name[i+1:]
    h=bytearray(512)
    h[:len(name)]=name
    h[345:345+len(prefix)]=prefix
    for pos,width,value in [(100,8,0o644),(108,8,0),(116,8,0),(124,12,size),(136,12,0)]:
        h[pos:pos+width-1]=format(value,'0%do'%(width-1)).encode()
    h[148:156]=b' '*8
    h[156]=48
    h[257:265]=b'ustar\x0000'
    h[148:156]=format(sum(h),'06o').encode()+b'\0 '
    return bytes(h)

def solve(mode,data):
    if mode=='encode':
        parts=[]
        for path,body in data:
            parts.extend([header(path,len(body)),body,bytes(-len(body)%512)])
        return b''.join(parts)+bytes(1024)
    pos=0
    entries=[]
    while len(data)-pos>=512:
        h=data[pos:pos+512]
        if h==bytes(512):
            if data[pos:]!=bytes(1024): raise ValueError("terminator")
            return entries
        name=h[:100].rstrip(b'\0')
        prefix=h[345:500].rstrip(b'\0')
        path=((prefix+b'/' if prefix else b'')+name).decode('ascii')
        size=int(h[124:135],8)
        if h!=header(path,size): raise ValueError("header")
        pos+=512
        body=data[pos:pos+size]
        pad=-size%512
        if len(body)!=size or data[pos+size:pos+size+pad]!=bytes(pad): raise ValueError("payload")
        entries.append((path,body))
        pos+=size+pad
    raise ValueError("truncated")
""",
        [['bytes(-len(body)%512)', 'bytes(512-len(body)%512)'], ["b''.join(parts)+bytes(1024)", "b''.join(parts)+bytes(512)"], ['if h!=header(path,size)', 'if h[:148]!=header(path,size)[:148]']],
        r"""def test_case_1():
    assert evaluate('encode',[])==bytes(1024)

def test_case_2():
    assert len(evaluate('encode',[('f',b'x')]))==2048""",
        r"""def test_case_3():
    p='a'*120+'/'+'b'*90
    items=[(p,b'x'*512),('z',b''),(p,b'1')]
    assert evaluate('decode',evaluate('encode',items))==items

def test_case_4():
    for p in ['/root','a/../q','x'*101]:
        try: evaluate('encode',[(p,b'')])
        except ValueError: continue
        assert False

def test_case_5():
    raw=evaluate('encode',[('foo',b'Z')])
    for bad in [raw[:-1],raw+bytes(1),raw[:148]+b'999999'+raw[154:],raw[:513]+b'x'+raw[514:]]:
        try: evaluate('decode',bad)
        except ValueError: continue
        assert False""",
    ),
    _task(
        'co_12_temporal_interval_algebra', 'events',
        """Named timelines start empty. Integer endpoints are half-open. ('put',name,l,r,string) overwrites
coverage and ('del',name,l,r) removes it. l>=r is empty. ('at',name,t) yields value or None.
('slice',name,l,r) yields ordered list of maximal nonempty (start,end,value) tuples clipped to
[l,r). ('join',left,right) yields ordered list of maximal (start,end,(left_value,right_value))
for simultaneous coverage. Coalesce adjacent equal values only. Return list of query results in
order; results capture time of query.""",
        r"""def solve(events):
    states={}
    answers=[]
    for op,name,*a in events:
        rows=states.setdefault(name,[])
        if op=='at':
            answers.append(next((v for l,r,v in rows if l<=a[0]<r),None))
        elif op=='slice':
            answers.append([(max(l,a[0]),min(r,a[1]),v) for l,r,v in rows if max(l,a[0])<min(r,a[1])])
        elif op=='join':
            other=states.get(a[0],[])
            result=[]
            i=j=0
            while i<len(rows) and j<len(other):
                l,r,v=rows[i]
                x,y,w=other[j]
                if max(l,x)<min(r,y): result.append((max(l,x),min(r,y),(v,w)))
                if r<=y: i+=1
                if y<=r: j+=1
            answers.append(result)
        else:
            x,y=a[:2]
            if x>=y: continue
            pieces=[]
            for l,r,v in rows:
                if l<x: pieces.append((l,min(r,x),v))
                if y<r: pieces.append((max(y,l),r,v))
            if op=='put': pieces.append((x,y,a[2]))
            merged=[]
            for l,r,v in sorted(pieces):
                if merged and merged[-1][1:]==(l,v):
                    merged[-1]=(merged[-1][0],r,v)
                else: merged.append((l,r,v))
            states[name]=merged
    return answers
""",
        [['l<=a[0]<r', 'l<=a[0]<=r'], ['merged[-1][1:]==(l,v)', 'merged[-1][1]>l and merged[-1][2]==v']],
        r"""def test_case_1():
    assert evaluate([('put','a',0,2,'v'),('at','a',2)])==[None]

def test_case_2():
    assert evaluate([('put','a',0,1,'v'),('put','a',1,3,'v'),('slice','a',0,3)])==[[(0,3,'v')]]""",
        r"""def test_case_3():
    assert evaluate([('put','a',-4,4,'x'),('del','a',-1,2),('slice','a',-3,3)])==[[(-3,-1,'x'),(2,3,'x')]]

def test_case_4():
    assert evaluate([('put','a',0,4,'x'),('put','b',1,5,'y'),('put','b',2,3,'z'),('join','a','b')])==[[(1,2,('x','y')),(2,3,('x','z')),(3,4,('x','y'))]]

def test_case_5():
    assert evaluate([('put','a',1,1,'x'),('join','a','b'),('put','a',0,5,'x'),('del','a',3,2),('slice','a',3,2),('join','a','a')])==[[],[],[(0,5,('x','x'))]]""",
    ),
)
