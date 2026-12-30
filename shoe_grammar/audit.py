"""Only this post hoc audit reads categories. Choose examples before scoring on test."""
import numpy as np
import json
from collections import defaultdict
from pathlib import Path
from grammar import expand,parse

names=['Sneakers','Heels','Ankle boots','Flat sandals','Knee-high boots','Flats']

def flatten(node,rules):
    i,x,y,args=node
    if i<8:return
    yield node
    left,right,dx,dy,_=rules[i-8]
    a,b,l,r=args
    yield from flatten((left,x,y,l),rules)
    yield from flatten((right,x+8*dx+a,y+8*dy+b,r),rules)

def instances(split,rules,db,rows):
    indices=np.where(db['split']==split)[0]
    result=defaultdict(dict)
    for k in indices:
        for root in parse(rows[k],rules):
            for node in flatten(root,rules):
                result[node[0]].setdefault(int(k),expand(node,rules))
    return result

def frequencies(bank,labels,split_mask,nrules):
    total=np.bincount(labels[split_mask],minlength=6)
    hits=np.array([np.bincount(labels[list(bank[i])],minlength=6) for i in range(8,8+nrules)])
    return hits,total

def choose(hits,total):
    # Per category, maximize absolute excess prevalence over all other classes.
    diff=hits/total-(hits.sum(1,keepdims=True)-hits)/(total.sum()-total)
    return diff.argmax(axis=0)+8

def run():
    db=np.load('masks.npz')
    rows=np.load('disks.npy')
    labels=db['classes']
    rules=json.loads(Path('grammar.json').read_text())
    val=instances(8,rules,db,rows)
    keys=choose(*frequencies(val,labels,db['split']==8,len(rules)))
    test=instances(9,rules,db,rows)
    h,t=frequencies(test,labels,db['split']==9,len(rules))
    stats=[]
    for j,k in enumerate(keys):
        v=h[k-8]
        stat=dict(category=names[j],rule=int(k),support=int(v[j]),total=int(t[j]),
                  others=int(v.sum()-v[j]),other_total=int(t.sum()-t[j]),
                  examples=[i for i in test[k] if labels[i]==j][:5])
        print(stat,rules[k-8])
        stats.append(stat)
    Path('audit.json').write_text(json.dumps(dict(selected=stats,prevalence=h.tolist(),categories=names,
                                                  counts=t.tolist()),indent=1)+'\n')
    return db,test,rules,stats

if __name__=='__main__':run()
