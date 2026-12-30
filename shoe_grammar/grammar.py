"""Bottom-up induction of a spatial grammar on unsigned 2D disk programs.

Disk radius 1..16 is split into an even/odd residual and one of eight types.
A rule expands to two children. Its second child takes a relative displacement
in an 8x8 cell. The instance supplies the low three bits of each component.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

def symbol(a,b):
    # Anchor the parent at the first child. Equal types are ordered by position.
    if a[:3]>b[:3]: a,b=b,a
    i,x,y=a[:3]
    j,u,v=b[:3]
    return (i,j,(u-x+4)//8,(v-y+4)//8)

def original(row):
    return [(int(r)//2,int(x),int(y),int(r)%2) for r,x,y in row if r>=0]

def related(a,b):
    return max(abs(a[1]-b[1]),abs(a[2]-b[2]))<=27

def pairs(nodes):
    return Counter(symbol(a,b) for i,a in enumerate(nodes) for b in nodes[i+1:] if related(a,b))

def merge(nodes,key,code):
    pool=list(nodes)
    done=[]
    for i,a in enumerate(pool):
        if a is None or a[0] not in key[:2]: continue
        for j in range(i+1,len(pool)):
            b=pool[j]
            if b is None or not related(a,b) or symbol(a,b)!=key:continue
            if a[:3]>b[:3]: a,b=b,a
            du,dv=b[1]-a[1]-8*key[2],b[2]-a[2]-8*key[3]
            assert -4<=du<4 and -4<=dv<4
            done.append((code,a[1],a[2],(du,dv,a[3],b[3])))
            pool[i]=pool[j]=None
            break
    return [x for x in pool if x is not None]+done,len(done)

def saving(key):
    # Root bits saved by joining two calls, before the one-off rule definition.
    return 12+sum(3 if v<8 else 8 for v in key[:2])-8-6

def learn(rows,limit=248):
    docs=[original(r) for r in rows]
    index=defaultdict(set)
    counts=Counter()
    def update(k,nodes,sign):
        for pair in pairs(nodes):
            counts[pair]+=sign
            if sign>0:index[pair].add(k)
            else:index[pair].remove(k)
    for k,nodes in enumerate(docs):update(k,nodes,1)
    rules=[]
    for t in range(limit):
        # Rank by distinct image support. Count extra non-overlapping instances
        # when applying the rule. A definition takes 24 bits.
        key=max(counts,key=lambda p:(counts[p]*saving(p),p))
        if counts[key]*saving(key)<=24:break
        occ=0
        for k in sorted(index[key]):
            old=docs[k]
            update(k,old,-1)
            docs[k],m=merge(old,key,8+t)
            assert m>0
            occ+=m
            update(k,docs[k],1)
        rules.append((*key,occ))
    return rules

def parse(row,rules):
    nodes=original(row)
    lookup={tuple(rule[:4]):code for code,rule in enumerate(rules,8)}
    while True:
        valid=[lookup[k] for k in pairs(nodes) if k in lookup]
        if not valid:return nodes
        code=min(valid)
        nodes,_=merge(nodes,tuple(rules[code-8][:4]),code)

def expand(node,rules):
    code,x,y,args=node
    if code<8:return [(2*code+args,x,y)]
    i,j,u,v,_=rules[code-8]
    a,b,l,r=args
    return expand((i,x,y,l),rules)+expand((j,x+8*u+a,y+8*v+b,r),rules)

def fit():
    train=np.load('masks.npz')['split']<8
    rules=learn(np.load('disks.npy')[train])
    print(len(rules),rules[:10])
    Path('grammar.json').write_text(json.dumps(rules,indent=1)+'\n')
if __name__=='__main__':fit()
