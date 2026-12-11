"""Blind HeldOut50 tasks, part B. Source strings are standalone fixture modules."""
from .bench_realistic import PUBLIC, RealisticTask


def task(name, spec, source, old, new, secondary, public, hidden):
    api = "from core import solve as evaluate\n"
    assert source.count(old) == source.count(secondary[0]) == 1
    def tests(body):
        return "from api import evaluate\n" + body.strip() + "\n"
    return RealisticTask(name, name, "Repair evaluate according to docs/spec.md.",
        {"docs/spec.md": spec.strip()+"\n", "src/api.py": api,
         "src/core.py": source.replace(old,new).replace(*secondary).strip()+"\n", PUBLIC: tests(public)},
        tests(hidden), {"src/core.py": source.strip()+"\n", "src/api.py": api},
        public.count("def test_"), hidden.count("def test_"),
        split="heldout50", final_evaluation_excluded=False)


_tasks = []
def add(*args):
    _tasks.append(task(*args))


add("ho_31_crt_noncoprime_solver",
"""evaluate(pairs) takes a list of integer (residue, modulus) tuples. Any nonpositive modulus raises ValueError even if other constraints contradict. Return None for incompatible congruences, otherwise (least nonnegative solution, LCM). Empty input returns (0,1).""",
"""
from math import gcd
def solve(pairs):
    if any(n <= 0 for _, n in pairs):
        raise ValueError("modulus")
    r, m = 0, 1
    for s, n in pairs:
        g = gcd(m,n)
        if (s-r) % g:
            return None
        q = n//g
        k = ((s-r)//g * pow(m//g,-1,q)) % q
        r += k*m
        m *= q
    return r,m
""", "((s-r)//g * pow(m//g,-1,q))", "(s-r)",
('q = n//g', 'q = n'),
"""
def test_merge():
    assert evaluate([(2,3),(3,5)]) == (8,15)
def test_shared():
    assert evaluate([(3,4),(1,6)]) == (7,12)
""",
"""
def test_brute():
    from math import lcm
    from random import Random
    rng=Random(31)
    for _ in range(150):
        p=[(rng.randrange(-20,20),rng.randrange(1,10)) for _ in range(3)]
        m=lcm(*(n for _,n in p))
        r=next((x for x in range(m) if all((x-s)%n==0 for s,n in p)),None)
        assert evaluate(p)==(None if r is None else (r,m))
def test_degenerate():
    assert evaluate([])==(0,1)
    assert evaluate([(1,1)]*2000)==(0,1)
    try: evaluate([(0,2),(1,2),(2,0)])
    except ValueError: pass
    else: assert False
def test_big():
    p=[(-1,2**120),(-1,3**75)]
    m=2**120*3**75
    assert evaluate(p)==evaluate(p[::-1])==(m-1,m)
""")

add("ho_27_lz77_sliding_codec",
"""evaluate(mode,data) maps bytes to bytes. Encode ('enc') left to right, choosing longest match up to 255 bytes at distance 1..255 in already produced output, allowing overlap. Ties use smallest distance. For length >=3 emit three bytes 1,distance,length. Otherwise emit 0,literal. No header or terminator. Decode ('dec') accepts any complete sequence of these tokens, including non-greedy parses. Unknown mode/tag, incomplete tokens, zero or unavailable distance, and lengths below three raise ValueError.""",
"""
def solve(mode,data):
    out=bytearray()
    i=0
    if mode=='enc':
        while i<len(data):
            best=0
            for d in range(1,min(i,255)+1):
                n=0
                while n<min(255,len(data)-i) and data[i+n]==data[i+n-d]:
                    n+=1
                if n>best:
                    best,dist=n,d
            if best>=3:
                out.extend((1,dist,best))
                i+=best
            else:
                out.extend((0,data[i]))
                i+=1
    elif mode=='dec':
        while i<len(data):
            tag=data[i]
            i+=1
            if tag==0 and i<len(data):
                out.append(data[i])
                i+=1
            elif tag==1 and i+2<=len(data):
                d,n=data[i:i+2]
                if not 1<=d<=len(out) or n<3:
                    raise ValueError("copy")
                for _ in range(n):
                    out.append(out[-d])
                i+=2
            else:
                raise ValueError("token")
    else:
        raise ValueError("mode")
    return bytes(out)
""","n<min(255,len(data)-i)","n<min(d,255,len(data)-i)",
('out.append(out[-d])', 'out.append(out[-1])'),
"""
def test_run():
    assert evaluate('enc',b'aaaa')==bytes([0,97,1,1,3])
def test_repeat():
    assert evaluate('enc',b'ababab')==bytes([0,97,0,98,1,2,4])
""",
"""
def test_invalid():
    for stream in ([0],[1,1],[2],[1,0,3],[1,1,3],[0,0,1,1,2]):
        try: evaluate('dec',bytes(stream))
        except ValueError: continue
        assert False
def test_limit():
    assert evaluate('enc',b'x'*259)==bytes([0,120,1,1,255,1,1,3])
def test_roundtrip():
    from random import Random
    r=Random(27)
    for n in range(70):
        data=bytes(r.randrange(5) for _ in range(n))
        assert evaluate('dec',evaluate('enc',data))==data
""")

add("ho_28_bwt_mtf_rle_codec",
"""evaluate('enc', data: bytes) returns (primary, runs). Sort all cyclic left rotations lexicographically, breaking ties by ascending starting offset. primary is the zero-based row of offset zero. Encode last-column bytes by their index in a move-to-front list initially 0..255, moving each accessed symbol to the front. runs is a list of (index, positive repetition count) tuples, maximally coalesced. Empty gives (0,[]). evaluate('dec',(primary,runs)) inverts last column by LF mapping. Input types are as specified, all numeric fields integers. Reject unknown mode, invalid indices/counts, consecutive equal runs and out-of-range primary with ValueError. For structurally valid non-encoder images return the LF traversal from primary, even if it revisits a row.""",
"""
def solve(mode,value):
    alphabet=list(range(256))
    if mode=='enc':
        data=value
        order=sorted(range(len(data)),key=lambda i:data[i:]+data[:i])
        runs=[]
        for i in order:
            sym=data[i-1]
            k=alphabet.index(sym)
            alphabet.insert(0,alphabet.pop(k))
            if runs and runs[-1][0]==k:
                runs[-1]=(k,runs[-1][1]+1)
            else:
                runs.append((k,1))
        return (order.index(0) if order else 0,runs)
    if mode!='dec':
        raise ValueError("mode")
    p,runs=value
    last=[]
    prev=None
    for k,n in runs:
        if not 0<=k<256 or n<1 or k==prev:
            raise ValueError("run")
        prev=k
        for _ in range(n):
            sym=alphabet.pop(k)
            alphabet.insert(0,sym)
            last.append(sym)
    if not 0<=p<max(1,len(last)):
        raise ValueError("row")
    lf=[0]*len(last)
    for rank,row in enumerate(sorted(range(len(last)),key=last.__getitem__)):
        lf[row]=rank
    out=bytearray()
    for _ in last:
        out.append(last[p])
        p=lf[p]
    return bytes(out[::-1])
""","sym=data[i-1]","sym=data[i]",
('lf[row]=rank', 'lf[rank]=row'),
"""
def test_pair():
    assert evaluate('enc',bytes([0,1]))==(0,[(1,2)])
def test_reversed():
    assert evaluate('enc',bytes([1,0]))==(1,[(1,2)])
""",
"""
def test_periodic():
    for d in (b'',b'xyz'*171,bytes(range(256)),bytes(500)):
        assert evaluate('dec',evaluate('enc',d))==d
def test_random():
    from random import Random
    rng=Random(28)
    for n in range(63):
        d=bytes(rng.randrange(7) for _ in range(n))
        assert evaluate('dec',evaluate('enc',d))==d
def test_invalid():
    for pair in ((1,[]),(0,[(256,1)]),(0,[(0,0)]),(0,[(1,1),(1,2)])):
        try: evaluate('dec',pair)
        except ValueError: continue
        assert False
""")

add("ho_26_huffman_canonical_codec",
"""evaluate('enc',bytes) returns (lengths,bits,payload) with lengths a dict from used byte values to integer code lengths. Repeatedly merge the two lowest-frequency subtrees breaking ties by smallest contained symbol. Singleton length is one. Assign canonical codes in (length,symbol) order starting at zero, increment then left-shift on length increases. Pack MSB first with zero trailing padding. bits counts meaningful bits. Empty yields ({},0,b''). evaluate('dec',triple) returns bytes. For typed inputs as above reject with ValueError unknown mode, symbols outside 0..255, lengths outside 1..255, incomplete or oversubscribed length trees (except singleton length one and empty), incorrect payload size, negative bits, nonzero padding, invalid or unfinished code. Decoding permits unused dictionary entries.""",
"""
from collections import Counter
from heapq import heapify,heappush,heappop

def solve(mode,value):
    if mode=='enc':
        heap=[(n,s,[s]) for s,n in Counter(value).items()]
        heapify(heap)
        lengths={s:0 for _,s,_ in heap}
        while len(heap)>1:
            a,x,left=heappop(heap)
            b,y,right=heappop(heap)
            for s in left+right:
                lengths[s]+=1
            heappush(heap,(a+b,min(x,y),left+right))
        if len(lengths)==1:
            lengths[heap[0][1]]=1
    elif mode=='dec':
        lengths,bits,payload=value
    else:
        raise ValueError("mode")
    code=width=0
    table={}
    for s,n in sorted(lengths.items(),key=lambda item:(item[1],item[0])):
        if not 0<=s<=255 or not 1<=n<=255:
            raise ValueError("length")
        code <<= n-width
        if code>=1<<n:
            raise ValueError("oversubscribed")
        table[s]=format(code,'0%db'%n)
        code+=1
        width=n
    if len(table)==1 and width!=1 or len(table)>1 and code!=1<<width:
        raise ValueError("incomplete")
    if mode=='enc':
        stream=''.join(table[s] for s in value)
        padded=stream+'0'*(-len(stream)%8)
        return lengths,len(stream),bytes(int(padded[i:i+8],2) for i in range(0,len(padded),8))
    if bits<0 or len(payload)!=(bits+7)//8:
        raise ValueError("size")
    stream=''.join(format(s,'08b') for s in payload)
    if '1' in stream[bits:]:
        raise ValueError("padding")
    inverse={v:k for k,v in table.items()}
    prefix=''
    out=bytearray()
    for bit in stream[:bits]:
        prefix+=bit
        if prefix in inverse:
            out.append(inverse[prefix])
            prefix=''
        elif len(prefix)>=width:
            raise ValueError("code")
    if prefix:
        raise ValueError("suffix")
    return bytes(out)
""","bytes(int(padded[i:i+8],2)","bytes(int(padded[i:i+8][::-1],2)",
("if '1' in stream[bits:]:", 'if bits and not payload:'),
"""
def test_pair():
    assert evaluate('enc',b'ab')==({97:1,98:1},2,bytes([64]))
def test_ties():
    assert evaluate('enc',b'abc')==({97:2,98:2,99:1},5,bytes([176]))
""",
"""
def test_uniform():
    for d in (b'',b'a'*13,bytes(range(256))*8):
        parts=evaluate('enc',d)
        assert evaluate('dec',parts)==d
        if len(set(d))==256: assert parts[2]==d
def test_property():
    from random import Random
    rng=Random(26)
    for n in range(2,72):
        d=bytes(rng.randrange(10) for _ in range(n))
        lengths,count,payload=evaluate('enc',d)
        assert count==sum(lengths[s] for s in d)
        assert evaluate('dec',(lengths,count,payload))==d
def test_reject():
    for triple in (({0:2},0,b''),({0:1},1,bytes([1])),({},1,bytes(1)),({0:1,1:1,2:1},0,b''),({0:1,1:2,2:2},1,bytes([128]))):
        try: evaluate('dec',triple)
        except ValueError: continue
        assert False
""")

def cases(name,spec,source,old,new,secondary,smoke,edges,property_test,stress):
    def check(label,rows):
        return f"def test_{label}():\n    for args, expected in {rows!r}:\n        assert evaluate(*args)==expected\n"
    public=''.join(check('smoke_'+str(i),[row]) for i,row in enumerate(smoke))
    hidden=check('edges',edges)+'\ndef test_property():\n'+property_test+'\ndef test_stress():\n'+stress+'\n'
    add(name,spec,source,old,new,secondary,public,hidden)


cases("ho_32_miller_rabin_pollard",
"""evaluate(n) for integer 1 <= n < 2**64 returns (is_prime, factors, totient, divisor_count). factors lists prime integers with multiplicity in ascending order. For 1 return (False,[],1,1). Out-of-domain integers raise ValueError.""",
"""
from math import gcd,prod
from collections import Counter
from random import Random
def prime(n):
    if n<2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n%p==0: return n==p
    d=n-1
    while d%2==0: d//=2
    for a in (2,325,9375,28178,450775,9780504,1795265022):
        if a%n==0: continue
        x=pow(a,d,n)
        k=d
        if x==1: continue
        while x!=n-1 and k!=n-1:
            x=x*x%n
            k*=2
        if x!=n-1: return False
    return True

def solve(n):
    if not 1<=n<2**64: raise ValueError("domain")
    rng=Random(n)
    def split(v):
        if v==1: return []
        if prime(v): return [v]
        d=2 if v%2==0 else v
        while d==v:
            x=y=rng.randrange(1,v)
            c=rng.randrange(1,v)
            d=1
            while d==1:
                x=(x*x+c)%v
                y=(y*y+c)%v
                y=(y*y+c)%v
                d=gcd(abs(x-y),v)
        return split(d)+split(v//d)
    f=sorted(split(n))
    phi=n
    for p in set(f): phi=phi//p*(p-1)
    return len(f)==1,f,phi,prod(k+1 for k in Counter(f).values())
""","prod(k+1 for k in Counter(f).values())","len(f)+1",
('for a in (2,325,9375,28178,450775,9780504,1795265022):', 'for a in (2,):'),
[((12,), (False,[2,2,3],4,6)),((15,), (False,[3,5],8,4))],
[((1,),(False,[],1,1)),((97,),(True,[97],96,2))],
"""    from math import gcd,prod
    for n in range(1,180):
        p,f,t,d=evaluate(n)
        assert prod(f)==n and f==sorted(f)
        assert t==sum(gcd(i,n)==1 for i in range(1,n+1))
        assert d==sum(n%i==0 for i in range(1,n+1))""",
"""    p,q=1000000007,1000000009
    assert evaluate(p*q)==(False,[p,q],(p-1)*(q-1),4)
    assert evaluate(2**61-1)[0]
    assert evaluate(1373653)==(False,[829,1657],828*1656,4)""")

cases("ho_33_exact_convex_hull_2d",
"""evaluate(points, queries) takes lists of integer coordinate pairs. Return (vertices, doubled_area, labels). vertices is a list of distinct extreme point tuples in CCW order starting at lexicographic minimum, omitting collinear interior points. A collinear hull lists sorted endpoints, a singleton lists itself. labels is a list of 'inside','outside','boundary' in query order. Degenerate hulls have boundary only on the segment or singleton, and no interior.""",
"""
def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def solve(points,queries):
    pts=sorted(set(map(tuple,points)))
    def chain(seq):
        h=[]
        for p in seq:
            while len(h)>=2 and cross(h[-2],h[-1],p)<=0: h.pop()
            h.append(p)
        return h
    h=chain(pts)[:-1]+chain(reversed(pts))[:-1] if len(pts)>1 else pts
    edges=list(zip(h,h[1:]+h[:1]))
    area=sum(a[0]*b[1]-a[1]*b[0] for a,b in edges)
    labels=[]
    for q in map(tuple,queries):
        signs=[cross(a,b,q) for a,b in edges]
        if any(v==0 and min(a,b)<=q<=max(a,b) for (a,b),v in zip(edges,signs)):
            labels.append('boundary')
        elif area and min(signs)>0: labels.append('inside')
        else: labels.append('outside')
    return h,area,labels
""","cross(h[-2],h[-1],p)<=0","cross(h[-2],h[-1],p)<0",
('min(a,b)<=q<=max(a,b)', 'True'),
[(([(0,0),(1,0),(2,0)],[]), ([(0,0),(2,0)],0,[])),(([(0,0),(1,0),(2,0),(0,1)],[(1,0)]), ([(0,0),(2,0),(0,1)],2,['boundary']))],
[(([],[(1,2)]),([],0,['outside'])),(([(1,1)],[(1,1),(2,2)]), ([(1,1)],0,['boundary','outside']))],
"""    from random import Random
    r=Random(33)
    for n in range(1,40):
        pts=[(r.randrange(-n,n+1),r.randrange(-n,n+1)) for _ in range(n)]
        box=[(-n,-n),(n,-n),(n,n),(-n,n)]
        assert evaluate(pts+box,pts)==(box,8*n*n,['boundary' if max(map(abs,p))==n else 'inside' for p in pts])""",
"""    n=10**40
    assert evaluate([(n+i,n+i) for i in range(1024)],[(n-1,n-1)])==([(n,n),(n+1023,n+1023)],0,['outside'])""")

cases("ho_34_segment_intersection_sweep",
"""evaluate(segments) takes integer endpoint pairs per closed segment. Return a list sorted by input index pair (i,j), i<j, of tuples (i,j,lo,hi) for all intersections. lo and hi are lexicographically ordered (Fraction,Fraction) endpoints of the intersection, equal for a point. Zero-length segments and duplicates are allowed.""",
"""
from fractions import Fraction as F
def cross(v,w): return v[0]*w[1]-v[1]*w[0]
def sub(v,w): return v[0]-w[0],v[1]-w[1]
def solve(segments):
    active=[]
    hits=[]
    for a,b,i in sorted((*sorted((tuple(a),tuple(b))),i) for i,(a,b) in enumerate(segments)):
        active=[item for item in active if item[1][0]>=a[0]]
        for c,d,j in active:
            v,w,e=sub(b,a),sub(d,c),sub(c,a)
            den=cross(v,w)
            if den:
                t,u=F(cross(e,w),den),F(cross(e,v),den)
                if not (0<=t<=1 and 0<=u<=1): continue
                lo=hi=(a[0]+t*v[0],a[1]+t*v[1])
            else:
                if cross(e,v) or cross(e,w): continue
                lo,hi=max(a,c),min(b,d)
                if lo>hi: continue
                lo,hi=tuple(map(F,lo)),tuple(map(F,hi))
            hits.append((min(i,j),max(i,j),lo,hi))
        active.append((a,b,i))
    return sorted(hits)
""","item[1][0]>=a[0]","item[1][0]>a[0]",
('if cross(e,v) or cross(e,w): continue', 'if cross(e,v): continue'),
[(( [((0,0),(1,1)),((1,1),(2,0))],),[(0,1,(1,1),(1,1))]),(( [((0,0),(0,4)),((0,2),(0,5))],),[(0,1,(0,2),(0,4))])],
[(([],),[]),(([((1,0),(1,0)),((0,0),(3,0))],),[(0,1,(1,0),(1,0))])],
"""    from fractions import Fraction as F
    for n in range(1,100):
        s=[((0,0),(n,1)),((0,1),(1,0))]
        p=(F(n,n+1),F(1,n+1))
        assert evaluate(s)==evaluate([x[::-1] for x in s])==[(0,1,p,p)]
    assert evaluate([((2,0),(2,0)),((0,1),(4,1))])==[]""",
"""    assert evaluate([((3*i,0),(3*i+1,1)) for i in range(2500)])==[]""")

cases("ho_45_token_bucket_gcra",
"""evaluate(tiers,requests) returns a list of (allowed:bool,retry_ns:int). tiers maps names to (positive integer interval_ns,positive integer capacity). Requests are (nondecreasing nonnegative integer time_ns, list of distinct existing tier names), costing one token from every listed tier atomically. Each tier initially has full burst capacity; a token regenerates every interval, preserving fractional credit up to capacity. Equivalently theoretical arrival time T starts at 0. Admission requires now >= T-(capacity-1)*interval at every tier. Success sets each selected T=max(T,now)+interval and returns (True,0). Failure changes no T and reports smallest delay to admission without intervening traffic.""",
"""
def solve(tiers,requests):
    tat=dict.fromkeys(tiers,0)
    out=[]
    for now,names in requests:
        wait=max([0]+[tat[k]-(tiers[k][1]-1)*tiers[k][0]-now for k in names])
        if not wait:
            for k in names: tat[k]=max(tat[k],now)+tiers[k][0]
        out.append((not wait,wait))
    return out
""","(tiers[k][1]-1)","tiers[k][1]",
('if not wait:', 'if names:'),
[(({'a':(5,1)},[(0,['a']),(0,['a'])]),[(True,0),(False,5)]),(({'x':(3,2)},[(7,['x'])]*3),[(True,0),(True,0),(False,3)])],
[(({},[(0,[])]),[(True,0)]),(({'a':(5,1),'b':(2,1)},[(0,['a']),(1,['a','b']),(1,['b'])]),[(True,0),(False,4),(True,0)])],
"""    from random import Random
    rng=Random(45)
    t=prev=0
    credit=21
    requests=[]
    expected=[]
    for _ in range(300):
        t+=rng.randrange(5)
        credit=min(21,credit+t-prev)
        prev=t
        ok=credit>=7
        expected.append((ok,max(0,7-credit)))
        if ok: credit-=7
        requests.append((t,['a']))
    assert evaluate({'a':(7,3)},requests)==expected""",
"""    t=10**30
    assert evaluate({'k':(13,1)},[(t+i,['k']) for i in range(1000)])==[(i%13==0,(-i)%13) for i in range(1000)]""")

cases("ho_46_cidr_lpm_trie",
"""evaluate(ops) uses integer addresses exclusively. Commands ('put',width,address,prefix,label), ('del',width,address,prefix), ('get',width,address), ('summary',width); widths are 32 or 128, addresses unsigned within width, prefix 0..width and labels strings. Mask host bits on writes/deletes. Delete absent prefix is a no-op. Return list of get and summary results. get returns longest-prefix label or None. summary returns sorted (network_integer,prefix) pairs covering union of routes in that family, ignoring labels, maximally aggregating sibling prefixes.""",
"""
from ipaddress import IPv4Network,IPv6Network,collapse_addresses
def solve(ops):
    roots={32:{},128:{}}
    entries={32:set(),128:set()}
    out=[]
    for op,w,*args in ops:
        node=roots[w]
        if op=='summary':
            cls=IPv4Network if w==32 else IPv6Network
            out.append([(int(n.network_address),n.prefixlen) for n in collapse_addresses(cls(k) for k in sorted(entries[w]))])
            continue
        a=args[0]
        p=w if op=='get' else args[1]
        best=node.get('label')
        for shift in range(w-1,w-p-1,-1):
            bit=(a>>shift)&1
            if op=='put': node=node.setdefault(bit,{})
            else: node=node.get(bit,{})
            best=node.get('label',best)
        key=(a>>(w-p)<<(w-p),p)
        if op=='put':
            entries[w].add(key)
            node['label']=args[2]
        elif op=='del':
            entries[w].discard(key)
            node.pop('label',None)
        else: out.append(best)
    return out
""","node.get('label',best)","node.get('label')",
("node.pop('label',None)", 'node.clear()'),
[(( [('put',32,0,0,'all'),('get',32,1)],),['all']),(( [('put',128,32,120,'v'),('get',128,73)],),['v'])],
[(( [('put',32,0,31,'a'),('put',32,2,31,'b'),('summary',32),('del',32,1,31),('summary',32)],),[[(0,30)],[(2,31)]] )],
"""    from random import Random
    r=Random(46)
    ops=[]
    routes={}
    expected=[]
    for i in range(250):
        a=r.getrandbits(32)
        p=r.randrange(33)
        if i%3:
            ops.append(('put',32,a,p,str(i)))
            routes[p,a>>(32-p)]=str(i)
        else:
            ops.append(('get',32,a))
            expected.append(next((routes[k,a>>(32-k)] for k in range(32,-1,-1) if (k,a>>(32-k)) in routes),None))
    assert evaluate(ops)==expected""",
"""    assert evaluate([('put',32,0,0,'d'),('put',32,0,4,'s'),('del',32,0,0),('get',32,1)])==['s']
    ops=[('put',128,i,128,'x') for i in range(512)]
    assert evaluate(ops+[('summary',128),('summary',32)])==[[(0,119)],[]]""")

cases("ho_29_protobuf_varint_wire",
"""evaluate('enc',fields) takes an ordered list of (field_number,value) tuples. Fixed schema: field 1 uint64 wire 0; 2 sint64 zigzag wire 0; 3 fixed32 wire 5; 4 fixed64 wire 1; 5 bytes wire 2. Integers unsigned unless signed explicitly. Encode keys as (number<<3)|wire in shortest unsigned little-endian base-128, same encoding for varints and byte lengths. Fixed integers little endian. Return bytes. evaluate('dec',bytes) returns original list including duplicates. Invalid mode, unknown keys, mismatched wires, truncated fields, overlong or overflowing varints, and out-of-range integers raise ValueError. Inputs use declared types.""",
"""
def var(n):
    if not 0<=n<2**64: raise ValueError("range")
    out=bytearray()
    while n>=128:
        out.append(128+n%128)
        n//=128
    out.append(n)
    return out
def solve(mode,value):
    keys={1:8,2:16,3:29,4:33,5:42}
    if mode=='enc':
        out=bytearray()
        for f,v in value:
            if f not in keys: raise ValueError("field")
            out.append(keys[f])
            if f==2: v=2*v if v>=0 else -2*v-1
            if f<=2: out.extend(var(v))
            elif f==5: out.extend(var(len(v))+v)
            else:
                size=4 if f==3 else 8
                if not 0<=v<1<<(8*size): raise ValueError("range")
                out.extend(v.to_bytes(size,'little'))
        return bytes(out)
    if mode!='dec': raise ValueError("mode")
    pos=0
    def read():
        nonlocal pos
        n=0
        for j in range(10):
            if pos==len(value): break
            b=value[pos]
            pos+=1
            n|=(b&127)<<(7*j)
            if b<128:
                if (j and b==0) or n>=2**64: break
                return n
        raise ValueError("varint")
    out=[]
    reverse={v:k for k,v in keys.items()}
    while pos<len(value):
        f=reverse.get(read())
        if f is None: raise ValueError("key")
        if f<=2:
            v=read()
            if f==2: v=(v>>1)^-(v&1)
        else:
            size=read() if f==5 else (4 if f==3 else 8)
            if size>len(value)-pos: raise ValueError("truncated")
            v=value[pos:pos+size]
            pos+=size
            if f!=5: v=int.from_bytes(v,'little')
        out.append((f,v))
    return out
""","-2*v-1","-2*v",
('if (j and b==0) or n>=2**64: break', 'if n>=2**64: break'),
[(('enc',[(2,-1)]),bytes([16,1])),(('enc',[(2,-65)]),bytes([16,129,1]))],
[(('dec',bytes([29,1,2,3,4,42,0])),[(3,0x04030201),(5,b'')]),(('enc',[]),b'')],
"""    from random import Random
    r=Random(29)
    fields=[(1,r.getrandbits(64)) for _ in range(64)]+[(2,-2**63),(2,2**63-1),(4,2**64-1),(5,bytes(range(256)))]
    assert evaluate('dec',evaluate('enc',fields))==fields""",
"""    for data in ([8,128,0],[8]+[255]*9+[2],[42,3,0],[31],[33,0],[136,0,0],[8,128]):
        try: evaluate('dec',bytes(data))
        except ValueError: continue
        assert False""")

cases("ho_47_tcp_reassembly_buffer",
"""evaluate(start,limit,segments) takes unsigned 32-bit initial sequence, nonnegative pending byte limit, and (seq,bytes,fin_bool) triples. At arrival unwrap seq to nearest offset relative to next expected position (half-space ties backward). First FIN sets exclusive end at max(next,unwrapped_start+payload_length); discard buffered bytes there or later. Ignore later FIN markers. Keep first byte received per offset, ignore delivered and past-end bytes. Drain contiguous prefix, then retain only lowest limit pending offsets. Return list after each arrival of (newly_delivered_bytes, finished_bool, pending_count). FIN consumes no data position.""",
"""
def solve(start,limit,segments):
    out=[]
    pos=0
    pending={}
    end=None
    for seq,data,fin in segments:
        offset=pos+((seq-start-pos+2**31)%2**32-2**31)
        if fin and end is None:
            end=max(pos,offset+len(data))
            pending={k:v for k,v in pending.items() if k<end}
        for k,v in enumerate(data,offset):
            if k>=pos and (end is None or k<end): pending.setdefault(k,v)
        ready=bytearray()
        while pos in pending:
            ready.append(pending.pop(pos))
            pos+=1
        if len(pending)>limit:
            pending={k:pending[k] for k in sorted(pending)[:limit]}
        out.append((bytes(ready),pos==end,len(pending)))
    return out
""","pending.setdefault(k,v)","pending[k]=v",
('pos+((seq-start-pos+2**31)%2**32-2**31)', 'seq-start'),
[(((0,8,[(1,b'b',False),(0,b'ax',True)])),[(b'',False,1),(b'ab',True,0)]),((5,3,[(6,b'z',True),(5,b'AB',False)]),[(b'',False,1),(b'Az',True,0)])],
[((2**32-1,0,[(0,b'b',False),(2**32-1,b'a',False),(0,b'b',True)]),[(b'',False,0),(b'a',False,0),(b'b',True,0)])],
"""    from random import Random
    rng=Random(47)
    data=bytes(range(128))
    for start in (0,2**32-55):
        order=list(range(128))
        rng.shuffle(order)
        rows=evaluate(start,128,[((start+i)%2**32,data[i:i+1],i==127) for i in order])
        assert b''.join(r[0] for r in rows)==data and rows[-1][1:] == (True,0)""",
"""    ops=[(i,b'x',False) for i in range(500,0,-1)]
    assert evaluate(0,8,ops+[(0,b'a',False)])[-1]==(b'a'+b'x'*8,False,0)""")

cases("ho_48_consistent_hash_ring",
"""evaluate(virtual, num, den, replicas, ops) uses positive integers, num>=den. Nodes and keys are ASCII strings without NUL. Commands ('add',node), ('del',node), ('place',key). Maintain active node set and primary placement counters initially zero on addition, forgotten on deletion; duplicate add/absent delete do nothing. Ring points are big-endian SHA256 of node + NUL + decimal virtual index (0-based), ties by node then index. Start at first point >= SHA256(key), wrapping. Form a distinct-node list by retaining each node's first occurrence in clockwise traversal. Choose first with current count below ceil(num*(sum(active counts)+1)/(den*active node count)). Increment only this primary. Return list of placement tuples, starting with primary and continuing in the distinct-node traversal list from that index, skipping repeats, wrapping for up to min(replicas,node count) distinct nodes. Empty yields ().""",
"""
from hashlib import sha256
from bisect import bisect_left
def digest(s): return sha256(s.encode('ascii')).digest()
def solve(virtual,num,den,replicas,ops):
    loads={}
    out=[]
    ring=[]
    for op,k in ops:
        if op!='place':
            if op=='add': loads.setdefault(k,0)
            else: loads.pop(k,None)
            ring=sorted((digest(n+chr(0)+str(i)),n,i) for n in loads for i in range(virtual))
            continue
        if not ring:
            out.append(())
            continue
        p=bisect_left(ring,(digest(k),))
        names=list(dict.fromkeys(n for _,n,_ in ring[p:]+ring[:p]))
        divisor=den*len(names)
        cap=(num*(sum(loads.values())+1)+divisor-1)//divisor
        i=next(i for i,n in enumerate(names) if loads[n]<cap)
        loads[names[i]]+=1
        out.append(tuple((names[i:]+names[:i])[:replicas]))
    return out
""","if loads[n]<cap","if True",
('digest(n+chr(0)+str(i))', 'digest(n+str(i))'),
[((1,1,1,1,[('add','a'),('add','b')]+[('place','x')]*2),[('a',),('b',)]),((2,1,1,2,[('add','a'),('add','b')]+[('place','x')]*2),[('a','b'),('b','a')])],
[((2,1,1,3,[('place','k'),('add','a'),('place','k')]),[(),('a',)])],
"""    from collections import Counter
    from hashlib import sha256
    nodes=['a','b','c','d']
    ring=sorted((sha256(n.encode()+bytes(1)+str(j).encode()).digest(),n) for n in nodes for j in range(5))
    keys=[str(i) for i in range(90)]
    expected=[]
    for key in keys:
        digest=sha256(key.encode()).digest()
        walk=sorted(ring,key=lambda point:(point[0]<digest,point))
        expected.append(tuple(dict.fromkeys(n for _,n in walk))[:3])
    assert evaluate(5,100,1,3,[('add',n) for n in nodes]+[('place',k) for k in keys])==expected
    ops=[('add',str(i)) for i in range(13)]+[('place',str(i)) for i in range(260)]
    rows=evaluate(7,1,1,4,ops)
    assert all(len(set(row))==4 for row in rows)
    assert set(Counter(row[0] for row in rows).values())=={20}""",
"""    ops=[('add','n'),('del','n'),('place','a')]*300
    assert evaluate(10,3,2,1,ops)==[()]*300""")

cases("ho_30_reed_solomon_gf256",
"""evaluate(mode,k,data,erasures) uses 1..32 parity symbols, total codeword length <=255, bytes in descending polynomial coefficient order. GF(256) primitive polynomial 0x11d, alpha=2. 'enc' returns systematic data followed by remainder on division of data*x**k by product (x-alpha**j), j=0..k-1. 'dec' returns message bytes, correcting erased indices (their received values arbitrary) plus at most one unknown error if k-len(erasures)>=2. Return None if no codeword within that bound. At most k distinct in-range erasures and valid sizes are preconditions; encoder erasures always empty.""",
"""
E=[1]
for _ in range(254):
    x=E[-1]*2
    E.append(x^0x11d if x>=256 else x)
L={x:i for i,x in enumerate(E)}
def mul(a,b): return E[(L[a]+L[b])%255] if a and b else 0
def val(poly,x):
    v=0
    for c in poly: v=mul(v,x)^c
    return v
def solve(mode,k,data,erasures):
    if mode=='enc':
        gen=[1]
        for j in range(k):
            nxt=gen+[0]
            for i,c in enumerate(gen): nxt[i+1]^=mul(c,E[j])
            gen=nxt
        buf=list(data)+[0]*k
        for i in range(len(data)):
            f=buf[i]
            for j,c in enumerate(gen): buf[i+j]^=mul(f,c)
        return data+bytes(buf[-k:])
    n=len(data)
    syn=[val(data,E[j]) for j in range(k)]
    loc=lambda p:E[n-1-p]
    filtered=syn[:]
    for p in erasures:
        filtered=[b^mul(loc(p),a) for a,b in zip(filtered,filtered[1:])]
    pos=list(erasures)
    if any(filtered):
        if len(filtered)<2 or not all(filtered[:2]): return None
        x=E[(L[filtered[1]]-L[filtered[0]])%255]
        p=n-1-L[x]
        if p<0 or p in pos: return None
        pos.append(p)
    m=len(pos)
    mat=[[E[(L[loc(p)]*i)%255] for p in pos]+[syn[i]] for i in range(m)]
    for i in range(m):
        pivot=next(j for j in range(i,m) if mat[j][i])
        mat[i],mat[pivot]=mat[pivot],mat[i]
        inv=E[-L[mat[i][i]]%255]
        mat[i]=[mul(t,inv) for t in mat[i]]
        for j,row in enumerate(mat):
            if j!=i:
                f=row[i]
                mat[j]=[a^mul(f,b) for a,b in zip(row,mat[i])]
    buf=bytearray(data)
    for p,row in zip(pos,mat): buf[p]^=row[-1]
    return None if any(val(buf,E[j]) for j in range(k)) else bytes(buf[:-k])
""","buf[-k:]","buf[:k]",
('p=n-1-L[x]', 'p=L[x]'),
[(('enc',1,b'A',[]),b'AA'),(('enc',2,bytes([1]),[]),bytes([1,3,2]))],
[(('dec',2,bytes([1,3,0]),[]),bytes([1])),(('enc',3,b'',[]),bytes(3)),(('dec',1,bytes([1,2]),[]),None)],
"""    from random import Random
    rng=Random(30)
    for k in range(2,12):
        msg=rng.randbytes(40)
        buf=bytearray(evaluate('enc',k,msg,[]))
        pos=rng.sample(range(len(buf)),k-1)
        for p in pos: buf[p]^=rng.randrange(1,256)
        assert evaluate('dec',k,bytes(buf),pos[:-1])==msg""",
"""    d=bytes(range(223))
    buf=bytearray(evaluate('enc',32,d,[]))
    buf[:32]=bytes(32)
    assert evaluate('dec',32,bytes(buf),list(range(32)))==d""")

cases("ho_35_simplex_exact_lp",
"""evaluate(A,b,c) maximizes c*x for Ax<=b, x>=0 with integer coefficients, rectangular dimensions, possibly empty. Return ('optimal',Fraction objective,tuple of Fraction coordinates), ('infeasible',None,None) or ('unbounded',None,None). Canonical pivot convention: slack variables follow originals in row order. Negate rows with negative RHS (surplus coefficient -1); append an artificial basic variable to each such row in row order after all slacks. Phase I maximizes negative sum of artificials. In each phase enter smallest index with positive reduced cost, leave by least nonnegative ratio then smallest basic index. After phase I eject artificial basics in row order by first nonbasic nonartificial nonzero column or delete redundant row. Phase II excludes artificial columns. Return this basic optimum.""",
"""
from fractions import Fraction as F
def solve(A,b,c):
    n,m=len(c),len(b)
    width=n+m+sum(v<0 for v in b)
    rows=[]
    basic=[]
    art=n+m
    for i,(a,rhs) in enumerate(zip(A,b)):
        sign=1 if rhs>=0 else -1
        row=[F(x*sign) for x in a]+[F(0)]*(width-n)+[F(abs(rhs))]
        row[n+i]=F(sign)
        if sign<0:
            row[art]=F(1)
            basic.append(art)
            art+=1
        else: basic.append(n+i)
        rows.append(row)
    def pivot(i,j):
        row=[x/rows[i][j] for x in rows[i]]
        for k,r in enumerate(rows):
            if k!=i: rows[k]=[x-r[j]*y for x,y in zip(r,row)]
        rows[i]=row
        basic[i]=j
    def opt(cost):
        while True:
            j=next((j for j,v in enumerate(cost) if v>sum(cost[k]*r[j] for k,r in zip(basic,rows))),None)
            if j is None: return True
            ratios=[(r[-1]/r[j],basic[i],i) for i,r in enumerate(rows) if r[j]>0]
            if not ratios: return False
            pivot(min(ratios)[2],j)
    opt([0]*(n+m)+[-1]*(width-n-m))
    if any(k>=n+m and r[-1] for k,r in zip(basic,rows)): return 'infeasible',None,None
    i=0
    while i<len(rows):
        if basic[i]>=n+m:
            j=next((j for j in range(n+m) if j not in basic and rows[i][j]),None)
            if j is None:
                del rows[i],basic[i]
                continue
            pivot(i,j)
        i+=1
    if not opt(list(c)+[0]*m): return 'unbounded',None,None
    x=[F(0)]*n
    for k,r in zip(basic,rows):
        if k<n: x[k]=r[-1]
    return 'optimal',sum((a*v for a,v in zip(c,x)),F(0)),tuple(x)
""","row[n+i]=F(sign)","row[n+i]=F(1)",
('if not ratios: return False', 'if not ratios: return True'),
[(( [[-1],[1]],[-2,5],[-1]),('optimal',-2,(2,))),(( [[-2],[1]],[-6,7],[-2]),('optimal',-6,(3,)))],
[(([],[],[1]),('unbounded',None,None)),(([[1],[-1]],[1,-2],[1]),('infeasible',None,None)),(([],[],[]),('optimal',0,()))],
"""    from fractions import Fraction as F
    for n in range(2,40):
        assert evaluate([[n,1],[1,n]],[1,1],[1,1])==('optimal',F(2,n+1),(F(1,n+1),)*2)""",
"""    A=[[1,-11,-5,18],[1,-3,-1,2],[1,0,0,0]]
    assert evaluate(A,[0,0,1],[10,-57,-9,-24])==('optimal',1,(1,0,1,0))""")

cases("ho_36_dfa_hopcroft_min",
"""evaluate(alphabet,left,right) takes a sorted list of distinct one-character symbols and two NFAs (start,finals,edges). States are integers; edges are (source,symbol_or_None,target), None means epsilon. For left return the reachable complete minimal DFA, labeled by BFS from initial state zero exploring alphabet order. Return (rows, accepting, equivalent), rows a list of destination tuples, accepting sorted list of final IDs, equivalent a bool comparing the two languages (including empty word).""",
"""
from collections import defaultdict,deque
def canonical(alpha,nfa):
    start,finals,edges=nfa
    adj=defaultdict(set)
    for u,a,v in edges: adj[u,a].add(v)
    def close(seeds):
        seen=set(seeds)
        todo=list(seen)
        while todo:
            for v in adj[todo.pop(),None]-seen:
                seen.add(v)
                todo.append(v)
        return frozenset(seen)
    subsets=[close([start])]
    ids={subsets[0]:0}
    rows=[]
    for S in subsets:
        row=[]
        for a in alpha:
            T=close(v for u in S for v in adj[u,a])
            if T not in ids:
                ids[T]=len(subsets)
                subsets.append(T)
            row.append(ids[T])
        rows.append(row)
    acc={i for i,S in enumerate(subsets) if S.intersection(finals)}
    blocks={frozenset(acc),frozenset(set(range(len(rows)))-acc)}-{frozenset()}
    work=set(blocks)
    while work:
        A=work.pop()
        for j in range(len(alpha)):
            pred={i for i,r in enumerate(rows) if r[j] in A}
            for B in blocks.copy():
                l,h=B&pred,B-pred
                if l and h:
                    blocks.remove(B)
                    blocks.update((l,h))
                    if B in work:
                        work.remove(B)
                        work.update((l,h))
                    else: work.add(min((l,h),key=len))
    part={i:min(B) for B in blocks for i in B}
    queue=[part[0]]
    ids={part[0]:0}
    result=[]
    for i in queue:
        dest=[]
        for v in rows[i]:
            k=part[v]
            if k not in ids:
                ids[k]=len(queue)
                queue.append(k)
            dest.append(ids[k])
        result.append(tuple(dest))
    return result,[j for j,i in enumerate(queue) if i in acc]
def solve(alphabet,left,right):
    d=canonical(alphabet,left)
    return *d,d==canonical(alphabet,right)
""","subsets=[close([start])]","subsets=[frozenset([start])]",
('d==canonical(alphabet,right)', 'd[1]==canonical(alphabet,right)[1]'),
[(([],(0,[1],[(0,None,1)]),(0,[0],[])),([()],[0],True)),((['a'],(0,[1],[(0,None,1)]),(0,[],[])),([(1,),(1,)],[0],False))],
[((['a','b'],(0,[],[]),(9,[],[])),([(0,0)],[],True))],
"""    for n in range(2,18):
        edges=[(i,'x',(i+1)%n) for i in range(n)]
        a=(0,[0],edges)
        b=(n,[0],[(n,None,0)]+edges[::-1])
        assert evaluate(['x'],a,b)==([( (i+1)%n,) for i in range(n)],[0],True)""",
"""    assert evaluate(['x'],(0,[0],[]),(0,[0],[(0,'x',0)]))[-1] is False
    edges=[(i,None,i+1) for i in range(800)]
    assert evaluate([], (0,[800],edges),(3,[3],[]))==([()],[0],True)""")

cases("ho_38_json_patch_rfc6902",
"""evaluate(doc,ops) returns (True,new_document) on success, (False,original_document) on any invalid operation, without mutating inputs. Inputs are JSON values; ops is a list. Operations require op and path strings, value for add/replace/test, from for copy/move. Ignore extra members. JSON pointers use empty root or slash-separated tokens with only ~0 and ~1 escapes. Objects use literal keys. Lists accept canonical nonnegative ASCII decimal indices; add allows length or '-' to append. All parents and targets must exist except final add destination. Add replaces object members. copy deep-copies, move removes then adds and forbids strict descendants; identical existing source/destination is a no-op. Copy/move destinations use add semantics. Root add/replace replaces document; root removal alone yields null. JSON equality distinguishes boolean from number and recursively ignores object order.""",
"""
from copy import deepcopy
def tokens(s):
    if s=='': return []
    if not isinstance(s,str) or not s.startswith('/'): raise ValueError
    out=[]
    for token in s[1:].split('/'):
        if '~' in token.replace('~0','').replace('~1',''): raise ValueError
        out.append(token.replace('~1','/').replace('~0','~'))
    return out
def key(obj,k,add=False):
    if isinstance(obj,dict): return k
    if not isinstance(obj,list): raise ValueError
    if add and k=='-': return len(obj)
    if not k.isascii() or not k.isdigit() or (len(k)>1 and k[0]=='0'): raise ValueError
    i=int(k)
    if i>=len(obj)+int(add): raise ValueError
    return i
def equal(a,b):
    if isinstance(a,bool)!=isinstance(b,bool): return False
    if isinstance(a,list): return isinstance(b,list) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    return a==b
def solve(doc,ops):
    root=deepcopy(doc)
    def get(path):
        obj=root
        for k in path: obj=obj[key(obj,k)]
        return obj
    def remove(path):
        nonlocal root
        if not path: root=None
        else:
            parent=get(path[:-1])
            del parent[key(parent,path[-1])]
    try:
        for op in ops:
            typ=op['op']
            path=tokens(op['path'])
            if typ=='test':
                if not equal(get(path),op['value']): raise ValueError
                continue
            if typ=='remove':
                remove(path)
                continue
            if typ in ('copy','move'):
                src=tokens(op['from'])
                value=deepcopy(get(src))
                if typ=='move':
                    if src==path: continue
                    if path[:len(src)]==src: raise ValueError
                    remove(src)
            elif typ in ('add','replace'):
                value=deepcopy(op['value'])
                if typ=='replace': get(path)
            else: raise ValueError
            if not path: root=value
            else:
                parent=get(path[:-1])
                k=key(parent,path[-1],typ!='replace')
                if isinstance(parent,list) and typ!='replace': parent.insert(k,value)
                else: parent[k]=value
    except (ValueError,KeyError,IndexError,TypeError): return False,doc
    return True,root
""","parent.insert(k,value)","parent.append(value)",
("if not equal(get(path),op['value']):", "if get(path)!=op['value']:"),
[(( [1,2],[{'op':'add','path':'/0','value':0}]),(True,[0,1,2])),(( [2,3,1],[{'op':'move','from':'/2','path':'/0'}]),(True,[1,2,3]))],
[(({'~/':[True]},[{'op':'test','path':'/~0~1/0','value':1}]),(False,{'~/':[True]})),(({},[{'op':'add','path':'','value':None}]),(True,None))],
"""    for k in ('01','-1','+0','٠','~2',' 0'):
        doc={'a':[1]}
        assert evaluate(doc,[{'op':'add','path':'/b','value':1},{'op':'remove','path':'/a/'+k}])==(False,doc)
        assert doc=={'a':[1]}""",
"""    doc={'a/b':{'~1':[]}}
    ops=[{'op':'copy','from':'/a~1b','path':'/copy'}]+[{'op':'add','path':'/copy/~01/-','value':i} for i in range(400)]
    assert evaluate(doc,ops)==(True,{'a/b':{'~1':[]},'copy':{'~1':list(range(400))}})
    assert evaluate(doc,[{'op':'move','from':'','path':'/x'}])==(False,doc)""")

cases("ho_37_slr1_parser_builder",
"""evaluate(productions,words) takes nonempty ordered list of (lhs, sequence of symbols) string productions; unique productions, empty RHS denotes epsilon. LHS symbols are nonterminals, all other grammar symbols terminals. First lhs is start. '$' and '' are reserved. Return (FIRST,FOLLOW,conflicts,results). FIRST and FOLLOW map every nonterminal to a sorted list, using '' for epsilon, '$' for EOF. Build augmented LR(0) state zero from augmented start, BFS labeling states by sorted outgoing symbol. Use SLR shifts/gotos and reductions indexed by zero-based input production on FOLLOW(lhs). conflicts is sorted list of (state,lookahead) with multiple distinct actions. For any conflict return results=[]; otherwise results lists acceptance booleans for the supplied sequences of terminal tokens. Unknown/reserved tokens reject.""",
"""
from collections import defaultdict
def solve(productions,words):
    start=productions[0][0]
    rules=[('',(start,))]+[(a,tuple(b)) for a,b in productions]
    by=defaultdict(list)
    for i,(a,b) in enumerate(rules[1:],1): by[a].append(i)
    first={a:set() for a in by}
    follow={a:set() for a in by}
    follow[start].add('$')
    def prefix(seq):
        result=set()
        for s in seq:
            f=first.get(s,{s})
            result.update(f-{''})
            if '' not in f: break
        else: result.add('')
        return result
    while True:
        size=sum(map(len,first.values()))+sum(map(len,follow.values()))
        for a,b in rules[1:]:
            first[a].update(prefix(b))
            for j,s in enumerate(b):
                if s in follow:
                    tail=prefix(b[j+1:])
                    follow[s].update(tail-{''})
                    if '' in tail: follow[s].update(follow[a])
        if size==sum(map(len,first.values()))+sum(map(len,follow.values())): break
    def close(items):
        seen=set(items)
        todo=list(seen)
        while todo:
            i,j=todo.pop()
            rhs=rules[i][1]
            if j<len(rhs):
                for k in by.get(rhs[j],()):
                    if (k,0) not in seen:
                        seen.add((k,0))
                        todo.append((k,0))
        return frozenset(seen)
    states=[close([(0,0)])]
    ids={states[0]:0}
    action=defaultdict(set)
    goto={}
    for q,S in enumerate(states):
        moves=defaultdict(set)
        for i,j in S:
            a,b=rules[i]
            if j<len(b): moves[b[j]].add((i,j+1))
            elif i:
                for t in follow[a]: action[q,t].add(('r',i))
            else: action[q,'$'].add(('a',0))
        for s,items in sorted(moves.items()):
            T=close(items)
            if T not in ids:
                ids[T]=len(states)
                states.append(T)
            goto[q,s]=ids[T]
            if s not in first: action[q,s].add(('s',ids[T]))
    conflicts=sorted(k for k,v in action.items() if len(v)>1)
    def parse(word):
        if any(t in ('$','') for t in word): return False
        stack=[0]
        for t in [*word,'$']:
            while True:
                choices=action[stack[-1],t]
                if not choices: return False
                op,k=next(iter(choices))
                if op=='a': return True
                if op=='s':
                    stack.append(k)
                    break
                a,b=rules[k]
                if b: del stack[-len(b):]
                stack.append(goto[stack[-1],a])
        return False
    return ({a:sorted(v) for a,v in first.items()},{a:sorted(v) for a,v in follow.items()},conflicts,[] if conflicts else [parse(w) for w in words])
""","follow[start].add('$')","follow[start].update(())",
("if '' in tail: follow[s].update(follow[a])", 'if not b[j+1:]: follow[s].update(follow[a])'),
[(( [('S',['a'])],[['a'],[]]),({'S':['a']},{'S':['$']},[],[True,False])),(( [('S',[])],[[],['x']]),({'S':['']},{'S':['$']},[],[True,False]))],
[(( [('S',['A']),('A',[])],[[]]),({'S':[''],'A':['']},{'S':['$'],'A':['$']},[],[True]))],
"""    r=[('S',['A','b']),('A',['a','A']),('A',[])]
    words=[['a']*k+['b'] for k in range(30)]
    first,follow,c,out=evaluate(r,words+[[],['$'],['a']])
    assert (first,follow,c)==({'S':['a','b'],'A':['','a']},{'S':['$'],'A':['b']},[])
    assert out==[True]*30+[False]*3""",
"""    r=[('E',['E','+','E']),('E',['x'])]
    assert evaluate([('S',['A','B']),('A',[]),('B',[])],[[]])[-1]==[True]
    assert evaluate(r,[['x']])[2:]==([(4,'+')],[])
    assert evaluate([('S',['S','a']),('S',[])],[['a']*1500])[-1]==[True]""")

cases("ho_39_semver_range_resolver",
"""evaluate(versions,range_text) returns first input spelling among highest-precedence matches, or None. Parse strict SemVer 2.0 MAJOR.MINOR.PATCH, optional -prerelease and +build dot identifiers of ASCII alnum/hyphen. Numeric core and numeric prerelease forbid leading zeroes. Ignore build for precedence. Compare core then prerelease (release higher, numeric before nonnumeric, lexical ASCII nonnumeric, shorter equal prefix first). Range alternatives split on ||; whitespace-separated terms within each are AND. Terms are full versions with optional =, <, <=, >, >=, ^ or ~ prefix, or standalone *. An entire alternative 'v - w' means inclusive full-version endpoints. ~ raises minor; ^ raises first nonzero core component, or patch if all zero, resetting later components to zero. Both include lower and exclude upper. A prerelease matches only alternatives explicitly mentioning a prerelease on its same core. Empty alternatives or malformed inputs raise ValueError, even if another alternative matches.""",
"""
import re
pat=r'(0|[1-9][0-9]*)'
ids=r'([0-9A-Za-z-]+(?:[.][0-9A-Za-z-]+)*)'
def parse(s):
    m=re.fullmatch('[.]'.join([pat]*3)+'(?:-'+ids+')?(?:[+]'+ids+')?',s)
    if not m: raise ValueError("version")
    a,b,c,pre,_=m.groups()
    seq=[]
    for t in pre.split('.') if pre else ():
        if t.isdigit() and len(t)>1 and t.startswith('0'): raise ValueError("leading zero")
        seq.append((0,int(t)) if t.isdigit() else (1,t))
    return (int(a),int(b),int(c)),int(not pre),tuple(seq)
def solve(versions,range_text):
    choices=[]
    for alt in range_text.split('||'):
        words=alt.split()
        if not words: raise ValueError("range")
        if len(words)==3 and words[1]=='-': words=['>='+words[0],'<='+words[2]]
        tests=[]
        prerelease=set()
        for term in words:
            if term=='*': continue
            m=re.fullmatch(r'(>=|<=|>|<|=|[~^])?(.+)',term)
            op,raw=m.groups()
            v=parse(raw)
            core,release,_=v
            if not release: prerelease.add(core)
            if op in ('~','^'):
                j=1 if op=='~' else next((i for i,x in enumerate(core) if x),2)
                upper=core[:j]+(core[j]+1,)+(0,)*(2-j)
                tests.append(('<',(upper,1,())))
                op='>='
            tests.append((op or '=',v))
        choices.append((tests,prerelease))
    best=None
    result=None
    for raw in versions:
        v=parse(raw)
        for tests,pre in choices:
            if not v[1] and v[0] not in pre: continue
            if all({'=':v==w,'>':v>w,'<':v<w,'>=':v>=w,'<=':v<=w}[op] for op,w in tests):
                if best is None or best<v: best,result=v,raw
    return result
""","next((i for i,x in enumerate(core) if x),2)","0",
('if not v[1] and v[0] not in pre: continue', 'if not v[1] and not pre: continue'),
[((['0.1.9','0.2.0'],'^0.1.0'),'0.1.9'),((['0.0.3','0.0.4'],'^0.0.3'),'0.0.3')],
[((['1.0.0+a','1.0.0+b'],'*'),'1.0.0+a'),((['2.0.0-alpha'],'*'),None),((['1.0.0-a.9','1.0.0-a.10'],'>=1.0.0-a.2 <1.0.0'),'1.0.0-a.10')],
"""    for i in range(20):
        vs=[f'1.{j}.0' for j in range(30)]
        assert evaluate(vs,f'1.0.0 - 1.{i}.0 || >3.0.0')==vs[i]
        assert evaluate(vs,f'~1.{i}.0')==vs[i]""",
"""    assert evaluate(['2.0.0-a'],'>=1.0.0-a <3.0.0') is None
    for bad in ('01.2.3','1.2.3-01','1.2','1.2.3+','1.2.3-a..b'):
        try: evaluate(['1.0.0'],'* || '+bad)
        except ValueError: continue
        assert False""")

cases("ho_40_glob_gitignore_matcher",
r"""evaluate(rules,paths) returns ignored booleans for (relative slash-separated path,is_directory) pairs. Components are nonempty, have no newline. Empty rules and leading # comments ignored; unescaped leading ! negates. Leading / anchors to root, as does any interior slash. Otherwise match component at any depth. A trailing / restricts rule to directories. Each prefix directory and final path is evaluated separately, last matching rule wins, default included. An ignored ancestor excludes descendants even if negated there. Glob components support * any substring, ? any character, bracket classes of literal ASCII alphanumerics and ascending ranges with optional initial !, backslash quotes next non-slash character. Patterns well formed. Whole component ** matches zero or more components except terminal ** following slash requires at least one descendant. Other stars match within a component only.""",
r"""
import re
from functools import lru_cache
def component(s):
    out=''
    i=0
    while i<len(s):
        c=s[i]
        i+=1
        if c=='\\':
            out+=re.escape(s[i])
            i+=1
        elif c=='*': out+='.*'
        elif c=='?': out+='.'
        elif c=='[':
            j=s.index(']',i)
            text=s[i:j]
            out+='['+('^'+text[1:] if text.startswith('!') else text)+']'
            i=j+1
        else: out+=re.escape(c)
    return re.compile(out)
def solve(rules,paths):
    compiled=[]
    for s in rules:
        if not s or s.startswith('#'): continue
        exclude=not s.startswith('!')
        if not exclude: s=s[1:]
        directory=s.endswith('/')
        if directory: s=s[:-1]
        anchored='/' in s
        parts=s.lstrip('/').split('/')
        compiled.append((exclude,directory,anchored,[None if p=='**' else component(p) for p in parts]))
    def ignored(path,directory):
        state=False
        for exc,only,anch,pats in compiled:
            if only and not directory: continue
            @lru_cache(None)
            def match(i,j):
                if i==len(pats): return j==len(path)
                p=pats[i]
                if p is None:
                    if i==len(pats)-1: return j<len(path) or i==0
                    return match(i+1,j) or j<len(path) and match(i,j+1)
                return j<len(path) and bool(p.fullmatch(path[j])) and match(i+1,j+1)
            if match(0,0 if anch else len(path)-1): state=exc
        return state
    result=[]
    for name,directory in paths:
        path=name.split('/')
        result.append(any(ignored(path[:i],i<len(path) or directory) for i in range(1,len(path)+1)))
    return result
""","0 if anch else len(path)-1","0",
('if i==len(pats)-1: return j<len(path) or i==0', 'if i==len(pats)-1: return True'),
[((['*.tmp'],[('dir/a.tmp',False)]),[True]),((['cache/'],[('a/cache/x',False)]),[True])],
[((['/a/**','!a/x'],[('a',True),('a/x',False),('a/b/y',False)]),[False,False,True]),((['d/','!d/x'],[('d/x',False)]),[True])],
"""    paths=[('src/'+'a/'*n+'b7',False) for n in range(30)]
    assert evaluate(['src/**/b[!a-f]'],paths)==[True]*30
    assert evaluate(['/src/b?'],paths)==[True]+[False]*29""",
r"""    paths=[('a/!x'+str(i),False) for i in range(250)]
    assert evaluate([r'\!x*','!*!x1*'],paths)==[not str(i).startswith('1') for i in range(250)]""")

cases("ho_41_lsm_memtable_compaction",
"""evaluate(levels,ops), levels>=1. ('put',key,string_value) and ('del',key) assign consecutive global versions starting at 1; retain all mutations in memory until explicit ('flush',) moves them into one new level-zero table (empty flush no-op). ('compact',i) merges all tables in levels i and min(i+1,last) to one table at destination; include destination even if source empty. For each key retain latest merged record plus latest merged record visible at each active snapshot sequence. At bottom discard a key entirely if newest retained record is a tombstone and every retained record is a tombstone and no older record of the key exists outside merge. No empty tables. ('snap',name) saves current version, replacing prior name; ('release',name) drops it. ('get',key,snap), ('scan',lo,hi,snap) read latest visible record across memory/all levels, excluding deleted values, inclusive scan returns sorted (key,value) tuples. snap=None for current, otherwise existing name. ('sizes',) returns tuple of total record counts in each disk level. Return list of read and sizes outputs. All keys and names strings.""",
"""
def solve(levels,ops):
    disk=[[] for _ in range(levels)]
    mem=[]
    seq=0
    snaps={}
    out=[]
    for op,*a in ops:
        if op in ('put','del'):
            seq+=1
            mem.append((seq,a[0],a[1] if op=='put' else None))
        elif op=='flush':
            if mem: disk[0].append(mem)
            mem=[]
        elif op=='snap': snaps[a[0]]=seq
        elif op=='release': del snaps[a[0]]
        elif op=='sizes': out.append(tuple(sum(map(len,level)) for level in disk))
        elif op=='compact':
            i=a[0]
            j=min(i+1,levels-1)
            tables=disk[i]+(disk[j] if j!=i else [])
            disk[i],disk[j]=[],[]
            outside=mem+[r for level in disk for tab in level for r in tab]
            groups={}
            for tab in tables:
                for r in tab: groups.setdefault(r[1],[]).append(r)
            merged=[]
            for key,records in groups.items():
                records.sort(reverse=True)
                keep={next((r for r in records if r[0]<=s),None) for s in [seq,*snaps.values()]}-{None}
                if j==levels-1 and all(r[2] is None for r in keep) and not any(k==key and t<records[0][0] for t,k,v in outside): continue
                merged.extend(keep)
            if merged: disk[j].append(merged)
        else:
            at=seq if a[-1] is None else snaps[a[-1]]
            latest={}
            for t,k,v in mem+[r for level in disk for tab in level for r in tab]:
                if t<=at and (k not in latest or latest[k][0]<t): latest[k]=(t,v)
            if op=='get': out.append(latest.get(a[0],(0,None))[1])
            else: out.append(sorted((k,v) for k,(_,v) in latest.items() if a[0]<=k<=a[1] and v is not None))
    return out
""","[seq,*snaps.values()]","[seq]",
('if t<=at and (k not in latest or latest[k][0]<t):', 'if k not in latest or latest[k][0]<t:'),
[((2,[('put','k','a'),('snap','s'),('put','k','b'),('flush',),('compact',0),('get','k','s')]),['a']),((1,[('put','k','v'),('snap','s'),('del','k'),('flush',),('compact',0),('sizes',)]),[(2,)])],
[((2,[('del','a'),('flush',),('compact',0),('sizes',)]),[(0,0)])],
"""    from random import Random
    r=Random(41)
    ops=[]
    state={}
    expected=[]
    for i in range(150):
        k=str(r.randrange(10))
        if i%3: state[k]=str(i); ops.append(('put',k,str(i)))
        else: state.pop(k,None); ops.append(('del',k))
        if i%5==0: ops.extend([('flush',),('compact',r.randrange(3))])
        ops.append(('scan','0','9',None))
        expected.append(sorted(state.items()))
    assert evaluate(3,ops)==expected""",
"""    ops=[('put','x','a'),('snap','s')]+[('put','x',str(i)) for i in range(400)]
    ops+= [('flush',),('compact',0),('sizes',),('release','s'),('del','x'),('flush',),('compact',0),('sizes',)]
    assert evaluate(2,ops)==[(0,2),(0,0)]""")

cases("ho_42_wal_aries_recovery",
"""evaluate(log,disk) takes a complete durable log ordered by integer LSN 1..len(log). Records ('write',txn,page,before,after), ('commit',txn), ('abort',txn), ('clr',txn,page,restored,undo_next), ('end',txn). Page values integers initially zero. Transaction and page names strings. Well-formed logs, unique transaction lifetimes, strict write locking through transaction end. CLR undo_next is zero or prior LSN of same transaction. disk maps page to (pageLSN,value) from any prior flush. Analyze log from start with initially empty dirty page table, first write/CLR establishes recLSN (no clean records). Repeat history from minimum recLSN, skipping updates already reflected on disk. Undo active/aborting losers in descending next-LSN order following same-transaction prevLSN, jumping via CLR undo_next. Undo write appends CLR restoring before and pointing to prevLSN. Return (page_value_dict, new_CLRs) including all touched or initially stored pages and listing only generated CLR tuples in order. No generated commit/end records are included.""",
"""
def solve(log,disk):
    pages=dict(disk)
    last={}
    prev={}
    status={}
    dirty={}
    for lsn,r in enumerate(log,1):
        kind,t=r[:2]
        prev[lsn]=last.get(t,0)
        last[t]=lsn
        if kind in ('write','clr'): dirty.setdefault(r[2],lsn)
        if kind in ('end','commit'): status[t]='done'
        else: status.setdefault(t,'active')
    for lsn in range(min(dirty.values(),default=len(log)+1),len(log)+1):
        r=log[lsn-1]
        if r[0] in ('write','clr') and lsn>=dirty[r[2]] and pages.get(r[2],(0,0))[0]<lsn:
            pages[r[2]]=(lsn,r[4] if r[0]=='write' else r[3])
    todo={last[t] for t in last if status[t]=='active'}
    clrs=[]
    while todo:
        lsn=max(todo)
        todo.remove(lsn)
        r=log[lsn-1]
        nxt=prev[lsn]
        if r[0]=='clr': nxt=r[4]
        if r[0]=='write':
            clrs.append(('clr',r[1],r[2],r[3],nxt))
            pages[r[2]]=(len(log)+len(clrs),r[3])
        if nxt: todo.add(nxt)
    return {k:v for k,(_,v) in pages.items()},clrs
""","pages[r[2]]=(len(log)+len(clrs),r[3])","pages[r[2]]=(len(log)+len(clrs),r[4])",
("if r[0]=='clr': nxt=r[4]", "if r[0]=='clr': nxt=prev[lsn]"),
[(( [('write','a','p',0,1)],{}),({'p':0},[('clr','a','p',0,0)])),(( [('write','a','p',2,3),('abort','a')],{'p':(0,2)}),({'p':2},[('clr','a','p',2,0)]))],
[(( [],{'a':(0,0)}),({'a':0},[])),(( [('write','t','p',0,2),('commit','t')],{}),({'p':2},[]))],
"""    for n in range(1,60):
        log=[('write','t','p',i,i+1) for i in range(n)]
        pages,clrs=evaluate(log,{'p':(n,n)})
        assert pages=={'p':0} and len(clrs)==n
        for k in (1,n):
            assert evaluate(log+clrs[:k],{})==(pages,clrs[k:])""",
"""    log=[('write',str(i),str(i),0,i) for i in range(300)]
    pages,clrs=evaluate(log,{})
    assert list(reversed([r[1] for r in clrs]))==[str(i) for i in range(300)]
    assert set(pages.values())=={0}""")

cases("ho_43_weighted_lfu_ttl_cache",
"""evaluate(capacity,events) processes (nondecreasing integer now,operation,*args). Expire all entries with deadline<=now before every event, even pinned. put(key,value,weight,ttl) installs at frequency 1 and newest recency, unpinned, deadline now+ttl or infinite for None. Existing entry replaced only on success. Evict sufficient unpinned other entries by lowest (frequency,last_access_event_index), or reject atomically if impossible. get(key) returns value or None, incrementing frequency and refreshing recency only on hit. pin/unpin(key) sets flag if present. Positive integer capacity, weights and finite TTLs; keys and values strings. Return (list of get results,(hits,misses,evicted_count,expired_count,rejected_put_count),sorted list of resident keys).""",
"""
def solve(capacity,events):
    cache={}
    hits=misses=expired=evicted=rejected=0
    out=[]
    for i,(now,op,*args) in enumerate(events):
        for k,r in list(cache.items()):
            if r[2] is not None and r[2]<=now:
                del cache[k]
                expired+=1
        k=args[0]
        if op=='get':
            if k in cache:
                r=cache[k]
                hits+=1
                r[3]+=1
                r[4]=i
                out.append(r[0])
            else:
                misses+=1
                out.append(None)
        elif op=='put':
            _,value,w,ttl=args
            size=sum(r[1] for key,r in cache.items() if key!=k)+w
            candidates=sorted((r[3],r[4],key) for key,r in cache.items() if key!=k and not r[5])
            victims=[]
            for _,__,key in candidates:
                if size<=capacity: break
                victims.append(key)
                size-=cache[key][1]
            if size>capacity:
                rejected+=1
                continue
            for key in victims: del cache[key]
            evicted+=len(victims)
            cache[k]=[value,w,None if ttl is None else now+ttl,1,i,False]
        elif k in cache: cache[k][5]=op=='pin'
    return out,(hits,misses,evicted,expired,rejected),sorted(cache)
""","r[2]<=now","r[2]<now",
('if key!=k and not r[5]', 'if key!=k'),
[((2,[(1,'put','a','v',1,2),(3,'get','a')]),([None],(0,1,0,1,0),[])),((3,[(0,'put','a','x',2,1),(1,'put','b','y',3,None)]),([],(0,0,0,1,0),['b']))],
[((2,[(0,'put','a','v',1,None),(0,'pin','a'),(0,'put','b','w',1,None),(0,'put','c','z',2,None)]),([],(0,0,0,0,1),['a','b']))],
"""    for n in range(2,30):
        ops=[(0,'put',str(i),'v',1,None) for i in range(n)]
        ops+=[(0,'get','0'),(0,'put','z','v',n-1,None)]
        assert evaluate(n,ops)==(['v'],(1,0,n-1,0,0),['0','z'])""",
"""    ops=[(i,'put','x','v',1,1) for i in range(1000)]
    assert evaluate(1,ops)==([],(0,0,0,999,0),['x'])""")

cases("ho_44_bplus_range_index",
"""evaluate(m,ops), order m>=3. Internal nodes have at most m children, leaves at most m-1 keys. Insert ('put',int_key,string_value), overwriting existing. Split overflow with ceil(item_count/2) children or keys on left. Separator is minimum key of right child. Delete ('del',key) absent no-op. Nonroot minimum leaf keys floor(m/2), internal children ceil(m/2). Underflow: within same parent borrow left last if possible then right first, else merge into left if available, otherwise absorb right. Repair upward and collapse singleton internal root. Empty root is a leaf. Return list of outputs of ('get',key) (value or None), ('scan',lo,hi) (sorted inclusive list of pairs), ('shape',) (levels from root each a list of tuples of node keys, internal tuples are separators).""",
"""
from bisect import bisect_left,bisect_right
class Node:
    def __init__(self,leaf,items):
        self.leaf=leaf
        self.items=items
        self.next=None
    def min_key(self):
        n=self
        while not n.leaf: n=n.items[0]
        return n.items[0][0]
    def keys(self):
        return [k for k,_ in self.items] if self.leaf else [c.min_key() for c in self.items[1:]]
def solve(m,ops):
    root=Node(True,[])
    out=[]
    for op,*args in ops:
        if op=='shape':
            level=[root]
            shape=[]
            while level:
                shape.append([tuple(n.keys()) for n in level])
                level=[c for n in level if not n.leaf for c in n.items]
            out.append(shape)
            continue
        key=args[0]
        n=root
        path=[]
        while not n.leaf:
            i=bisect_right(n.keys(),key)
            path.append((n,i))
            n=n.items[i]
        i=bisect_left(n.keys(),key)
        found=i<len(n.items) and n.items[i][0]==key
        if op=='get':
            out.append(n.items[i][1] if found else None)
        elif op=='scan':
            rows=[]
            while n:
                while i<len(n.items) and n.items[i][0]<=args[1]:
                    rows.append(n.items[i])
                    i+=1
                if i<len(n.items): break
                n=n.next
                i=0
            out.append(rows)
        elif op=='put':
            if found: n.items[i]=(key,args[1])
            else: n.items.insert(i,(key,args[1]))
            while len(n.items)>m-int(n.leaf):
                cut=(len(n.items)+1)//2
                right=Node(n.leaf,n.items[cut:])
                del n.items[cut:]
                if n.leaf: right.next,n.next=n.next,right
                if not path:
                    root=Node(False,[n,right])
                    break
                parent,j=path.pop()
                parent.items.insert(j+1,right)
                n=parent
        elif found:
            del n.items[i]
            while path:
                minimum=m//2 if n.leaf else (m+1)//2
                if len(n.items)>=minimum: break
                parent,j=path.pop()
                left=parent.items[j-1] if j else None
                right=parent.items[j+1] if j+1<len(parent.items) else None
                if left and len(left.items)>minimum:
                    n.items.insert(0,left.items.pop())
                    break
                if right and len(right.items)>minimum:
                    n.items.append(right.items.pop(0))
                    break
                if left:
                    left.items.extend(n.items)
                    left.next=n.next
                    parent.items.pop(j)
                else:
                    n.items.extend(right.items)
                    n.next=right.next
                    parent.items.pop(j+1)
                n=parent
            if not root.leaf and len(root.items)==1: root=root.items[0]
    return out
""","cut=(len(n.items)+1)//2","cut=len(n.items)//2",
('minimum=m//2 if n.leaf else (m+1)//2', 'minimum=1'),
[((3,[('put',i,str(i)) for i in range(3)]+[('shape',)]),[[[(2,)],[(0,1),(2,)]]]),((5,[('put',i,str(i)) for i in range(5)]+[('shape',)]),[[[(3,)],[(0,1,2),(3,4)]]])],
[((4,[('get',1),('shape',),('scan',0,1)]),[None,[[()]],[]])],
"""    from random import Random
    r=Random(44)
    for m in range(3,8):
        ops=[]
        model={}
        answers=[]
        for i in range(300):
            k=r.randrange(70)
            if r.randrange(2): model[k]=str(i); ops.append(('put',k,str(i)))
            else: model.pop(k,None); ops.append(('del',k))
            ops.append(('scan',k,k+9))
            answers.append(sorted((x,v) for x,v in model.items() if k<=x<=k+9))
        assert evaluate(m,ops)==answers""",
"""    prefix=[('put',i,'x') for i in range(5)]
    assert evaluate(4,prefix+[('del',4),('shape',),('del',0),('shape',)])==[[[(2,)],[(0,1),(2,3)]],[[(1,2,3)]]]
    for m in (3,4,5):
        ops=[('put',i,'x') for i in range(200)]
        for i in range(200):
            ops.extend([('del',i),('get',i)])
        assert evaluate(m,ops+[('shape',)])==[None]*200+[[[()]]]""")

add("ho_49_merkle_audit_proof",
"""evaluate(mode,*args) uses raw 32-byte SHA256 digests. root(leaves) returns H(empty) for empty list, H(byte 0 || leaf) for singleton, otherwise H(byte 1 || left || right), split at largest power of two strictly below size. leaves are bytes. audit(leaves,index) returns list of sibling hashes bottom up. verify(leaf,index,size,proof,root) returns inclusion bool. consistency(leaves,old_size) generates RFC6962 consistency list for prefix to full tree: SUB(m,D,known) for equal sizes yields [] if known else [root(D)]; if m<=split recurse left with same known then append right hash, else recurse right with m-split and known=False then append left hash. Initially known=True; empty prefix gives []. check(old_size,new_size,old_root,new_root,proof) verifies both roots from consistency proof, rejecting missing/extra/wrong-sized hashes. For empty prefix require canonical empty old root and empty proof; equal sizes also require equal roots. Generation out-of-range indices/sizes or unknown modes raise ValueError. Verification returns False for invalid bounds or digest lengths.""",
"""
from hashlib import sha256
def h(data): return sha256(data).digest()
def join(a,b): return h(bytes([1])+a+b)
def split(n): return 1<<((n-1).bit_length()-1)
def tree(d):
    if not d: return h(b'')
    if len(d)==1: return h(bytes(1)+d[0])
    k=split(len(d))
    return join(tree(d[:k]),tree(d[k:]))
def audit(d,i):
    if len(d)==1: return []
    k=split(len(d))
    if i<k: return audit(d[:k],i)+[tree(d[k:])]
    return audit(d[k:],i-k)+[tree(d[:k])]
def proof(d,m,known):
    if m==len(d): return [] if known else [tree(d)]
    k=split(len(d))
    if m<=k: return proof(d[:k],m,known)+[tree(d[k:])]
    return proof(d[k:],m-k,False)+[tree(d[:k])]
def solve(mode,*args):
    if mode=='root': return tree(args[0])
    if mode in ('audit','consistency'):
        d,i=args
        if mode=='audit' and 0<=i<len(d): return audit(d,i)
        if mode=='consistency' and 0<=i<=len(d): return proof(d,i,True) if i else []
        raise ValueError("index")
    if mode=='verify':
        leaf,i,n,path,root=args
        if not 0<=i<n or any(len(x)!=32 for x in [root,*path]): return False
        directions=[]
        while n>1:
            k=split(n)
            directions.append(i<k)
            if i<k: n=k
            else: i,n=i-k,n-k
        if len(path)!=len(directions): return False
        v=tree([leaf])
        for left,s in zip(reversed(directions),path): v=join(v,s) if left else join(s,v)
        return v==root
    if mode!='check': raise ValueError("mode")
    m,n,old,new,path=args
    if not 0<=m<=n or any(len(x)!=32 for x in [old,new,*path]): return False
    if not m: return old==tree([]) and not path and (n>0 or new==old)
    it=iter(path)
    def recover(m,n,known):
        if m==n:
            v=old if known else next(it)
            return v,v
        k=split(n)
        if m<=k:
            a,b=recover(m,k,known)
            return a,join(b,next(it))
        a,b=recover(m-k,n-k,False)
        side=next(it)
        return join(side,a),join(side,b)
    try: pair=recover(m,n,True)
    except StopIteration: return False
    return pair==(old,new) and next(it,None) is None
""","h(bytes(1)+d[0])","h(d[0])",
('if m<=k: return proof', 'if m<k: return proof'),
"""
def test_leaf():
    from hashlib import sha256
    assert evaluate('root',[b'a'])==sha256(bytes(1)+b'a').digest()
def test_audit():
    from hashlib import sha256
    assert evaluate('audit',[b'a',b'b'],0)==[sha256(bytes(1)+b'b').digest()]
""",
"""
def test_inclusion():
    d=[bytes([i]) for i in range(35)]
    root=evaluate('root',d)
    for i,leaf in enumerate(d):
        p=evaluate('audit',d,i)
        assert evaluate('verify',leaf,i,len(d),p,root)
        assert not evaluate('verify',leaf+b'z',i,len(d),p,root)
        assert not evaluate('verify',leaf,i,len(d),p+[root],root)
def test_consistency():
    d=[bytes([i]) for i in range(36)]
    for n in range(1,len(d)+1):
        new=evaluate('root',d[:n])
        for m in range(1,n+1):
            old=evaluate('root',d[:m])
            p=evaluate('consistency',d[:n],m)
            assert evaluate('check',m,n,old,new,p)
            assert not evaluate('check',m,n,old,new,p+[new])
            if p: assert not evaluate('check',m,n,old,new,[bytes(32),*p[1:]])
def test_edges():
    from hashlib import sha256
    h=lambda b:sha256(b).digest()
    a,b,c=[h(bytes([0,i])) for i in range(3)]
    d=[bytes([i]) for i in range(3)]
    assert evaluate('consistency',d,2)==[c]
    assert evaluate('audit',d,2)==[h(bytes([1])+a+b)]
    assert evaluate('check',0,0,h(b''),h(b''),[])
    assert not evaluate('check',0,0,h(b''),bytes(32),[])
""")

cases("ho_50_ical_rrule_expander",
"""evaluate(start,rule,end) returns sorted list of ISO Gregorian dates in inclusive [start,end] matching rule. Date strings YYYY-MM-DD, years 0001..9999. This date-only RRULE subset uses well-formed uppercase semicolon-separated NAME=VALUE fields, FREQ required, positive INTERVAL default 1, optional positive COUNT, inclusive UNTIL (YYYYMMDD). DTSTART is an anchor included only if it matches. Active periods measured from start day, Monday of start week, start month, or start year by FREQ. BYMONTH and BYMONTHDAY comma lists filter candidates (negative month days count from end). BYDAY comma alternatives MO..SU optionally prefixed by signed nonzero ordinal for MONTHLY/YEARLY. Ordinals count within month for MONTHLY or YEARLY with BYMONTH, within year otherwise. All filters intersect. Without BYDAY/BYMONTHDAY, MONTHLY and YEARLY require start day of month; YEARLY also requires start month unless BYMONTH present. WEEKLY without BYDAY requires start weekday. DAILY has no implicit filter. COUNT counts emitted dates; skip nonexistent days.""",
"""
from datetime import date,timedelta
from calendar import monthrange,isleap
def solve(start,rule,end):
    first=date.fromisoformat(start)
    last=date.fromisoformat(end)
    fields=dict(term.split('=') for term in rule.split(';'))
    f=fields['FREQ']
    if 'UNTIL' in fields: last=min(last,date.fromisoformat(fields['UNTIL']))
    interval=int(fields.get('INTERVAL',1))
    limit=int(fields.get('COUNT',10**10))
    def nums(k): return set(map(int,fields[k].split(','))) if k in fields else set()
    months,days=nums('BYMONTH'),nums('BYMONTHDAY')
    weekdays='MO TU WE TH FR SA SU'.split()
    by=[(weekdays.index(s[-2:]),int(s[:-2]) if s[:-2] else None) for s in fields.get('BYDAY','').split(',') if s]
    out=[]
    for ordinal in range(first.toordinal(),last.toordinal()+1):
        d=date.fromordinal(ordinal)
        delta=ordinal-first.toordinal()
        period={'DAILY':delta,'WEEKLY':(delta+first.weekday())//7,'MONTHLY':12*(d.year-first.year)+d.month-first.month,'YEARLY':d.year-first.year}[f]
        if period%interval or months and d.month not in months: continue
        length=monthrange(d.year,d.month)[1]
        if days and d.day not in days and d.day-length-1 not in days: continue
        if by:
            pos=d.day
            span=length
            if f=='YEARLY' and not months:
                pos=ordinal-date(d.year,1,1).toordinal()+1
                span=365+isleap(d.year)
            if not any(d.weekday()==w and k in (None,(pos-1)//7+1,-((span-pos)//7+1)) for w,k in by): continue
        elif f=='WEEKLY' and d.weekday()!=first.weekday(): continue
        if not days and not by and f in ('MONTHLY','YEARLY'):
            if d.day!=first.day or f=='YEARLY' and not months and d.month!=first.month: continue
        out.append(d.isoformat())
        if len(out)==limit: break
    return out
""","d.day-length-1","d.day-length",
("if f=='YEARLY' and not months:", "if f=='YEARLY':"),
[(('2024-01-01','FREQ=MONTHLY;BYMONTHDAY=-1;COUNT=2','2024-05-01'),['2024-01-31','2024-02-29']),(('2023-01-01','FREQ=MONTHLY;BYMONTHDAY=-2;COUNT=2','2023-05-01'),['2023-01-30','2023-02-27'])],
[(('2024-02-29','FREQ=YEARLY;COUNT=2','2030-01-01'),['2024-02-29','2028-02-29']),(('2024-01-01','FREQ=YEARLY;BYDAY=-1FR;UNTIL=20241231','2025-12-31'),['2024-12-27'])],
"""    from datetime import date,timedelta
    for n in range(1,15):
        a=date(2024,1,n)
        result=evaluate(a.isoformat(),'FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,FR;COUNT=8','2024-08-01')
        days=[a+timedelta(days=i) for i in range(112)]
        assert result==[d.isoformat() for d in days if ((d-a).days+a.weekday())//7%2==0 and d.weekday() in (0,4)][:8]""",
"""    out=evaluate('1900-01-01','FREQ=YEARLY;BYMONTH=2;BYDAY=2MO','2100-12-31')
    from datetime import date
    assert len(out)==201 and all(date.fromisoformat(d).weekday()==0 and 8<=int(d[-2:])<=14 for d in out)""")

HELDOUT50_B: tuple[RealisticTask, ...] = tuple(sorted(_tasks, key=lambda t: t.task_id))

