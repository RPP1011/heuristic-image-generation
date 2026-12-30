"""Induce one-hole operators and loops from a dictionary of ordered binary joins."""
from collections import defaultdict,Counter
import numpy as np

def factor(book):
    # join(H, offset, T) becomes the unary operator A(T). Factor A(A(T))
    # into A(2,T) when head H and both offset bins agree exactly.
    slots={}
    grouped=defaultdict(dict)
    for token,(head,tail,u,v,_) in enumerate(book,8):
        key=head,u,v
        n=1
        if tail in slots and slots[tail][0]==key:
            _,tail,count=slots[tail]
            n+=count
        slots[token]=key,tail,n
        chain=grouped[key].setdefault(tail,[])
        assert len(chain)==n-1
        chain.append(token)
    # Sort by first occurrence, then reserve adjacent IDs for all lengths.
    ops=[]
    mapping={i:i for i in range(8)}
    for (head,u,v),tails in grouped.items():
        branches=[]
        for tail,chain in tails.items():
            for token in chain:mapping[token]=len(mapping)
            branches.append([tail,len(chain)])
        ops.append(dict(head=head,offset=[u,v],branches=branches))
    for op in ops:
        op['head']=mapping[op['head']]
        for b in op['branches']:b[0]=mapping[b[0]]
    return ops,mapping

def index(ops):
    # One instruction ID indexes the operator, its tail and the trip count.
    return [(j,t,n) for j,op in enumerate(ops)
            for t,k in op['branches'] for n in range(1,k+1)]

def arguments(code,args,ops,slots):
    if code<8:return args
    j,t,n=slots[code-8]
    steps=[]
    for _ in range(n):
        a,b,l,args=args
        steps.append([a,b,arguments(ops[j]['head'],l,ops,slots)])
    return [steps,arguments(t,args,ops,slots)]

def compile_doc(doc,ops,mapping,slots):
    return [[mapping[c],x,y,arguments(mapping[c],a,ops,slots)] for c,x,y,a in doc]

def walk(code,x,y,args,ops,slots,visitor=None):
    """Execute folded bytecode, optionally collecting the actual instruction calls."""
    if code<8:
        yield (2*code+args,x,y)
        return
    j,tail,n=slots[code-8]
    if visitor:visitor(j,tail,n,x,y,args)
    op=ops[j]
    dx,dy=op['offset']
    steps,base=args
    assert len(steps)==n
    for a,b,child in steps:
        yield from walk(op['head'],x,y,child,ops,slots,visitor)
        x+=8*dx+a
        y+=8*dy+b
    yield from walk(tail,x,y,base,ops,slots,visitor)

def quantize(counts):
    # Positive empirical probability table. Greedy allocation maximizes
    # smoothed log likelihood under the constraint that frequencies sum to 32.
    w=np.array(counts,dtype=float)+.5
    f=np.ones(8,dtype=int)
    for _ in range(24):
        f[np.argmax(w*np.log1p(1/f))]+=1
    return f.tolist()

def train(docs,ops,slots):
    count=[np.zeros((2,8),int) for _ in ops]
    calls=[Counter() for _ in ops]
    joined=[[] for _ in ops]
    def visit(j,t,n,x,y,args):
        calls[j][n]+=1
        for a,b,_ in args[0]:
            count[j][0,a+4]+=1
            count[j][1,b+4]+=1
            joined[j].append([a+8*ops[j]['offset'][0],b+8*ops[j]['offset'][1]])
    for doc in docs:
        for node in doc:list(walk(*node,ops,slots,visit))
    for op,C,cs,obs in zip(ops,count,calls,joined):
        op['tables']=[]
        for hist in C:
            f=quantize(hist)
            saved=float(hist@np.log2(np.array(f)/4))
            # Amortize 35 table bits over a 1,024-shoe batch.
            op['tables'].append(f if saved*1024/len(docs)>35 else None)
        op['calls']=dict(cs)
        op['step']=np.mean(obs,axis=0).round(5).tolist()
        # The editor's continuous controls use the learned covariance of steps.
        w,V=np.linalg.eigh(np.cov(np.array(obs).T))
        op['modes']=(V[:,::-1]*np.sqrt(np.maximum(w[::-1],0))).T.round(5).tolist()
    return ops
