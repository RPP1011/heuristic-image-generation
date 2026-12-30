"""Withhold maximum-length executions while learning a step for each loop."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from traces import read,data,BOOK
from ops import compile_doc,walk,index,factor

def collect():
    _,split=data()
    ops,mapping=factor(BOOK)
    slots=index(ops)
    families={(j,t):n for j,o in enumerate(ops) for t,n in o['branches'] if n>1}
    traces=defaultdict(list)
    pooled=defaultdict(list)
    for i,doc in enumerate(read()):
        def visit(j,t,n,x,y,args):
            if split[i]<8:
                for a,b,_ in args[0]:
                    pooled[tuple(ops[j]['offset'])].append((i,a,b))
            if (j,t) in families:
                points=np.array([a[:2] for a in args[0]])+8*np.array(ops[j]['offset'])
                traces[j,t].append((i,int(split[i]),points))
        for z in compile_doc(doc,ops,mapping,slots):
            list(walk(*z,ops,slots,visit))
    return ops,families,traces,pooled

def evaluate():
    ops,families,traces,pooled=collect()
    results=[]
    for (j,t),n in families.items():
        calls=traces[j,t]
        # Exclude entire training products wherever a longest invocation occurs.
        exclude={i for i,_,p in calls if len(p)==n}
        train=[p for i,s,p in calls if s<8 and i not in exclude]
        test=[p for i,s,p in calls if s==9 and len(p)==n]
        if not test:continue
        step=np.concatenate(train).mean(0)
        naive=8*np.array(ops[j]['offset'])
        pool=pooled[tuple(ops[j]['offset'])]
        common=naive+np.mean([(a,b) for i,a,b in pool if i not in exclude],axis=0)
        # The comparison is conditional on the anchor, the number of steps
        # and the continuation. Only the placement of the continuation is hidden.
        end=np.stack(test).sum(1)
        err=lambda d:np.linalg.norm(end-n*d,axis=1)
        results.append(dict(operator=j,tail=t,steps=n,short_train=len(train),
            test_calls=len(test),test_products=len({i for i,s,p in calls if s==9 and len(p)==n}),
            fitted=step.tolist(),bin_center=naive.tolist(),
            pooled_error=float(err(common).mean()),learned_error=float(err(step).mean()),center_error=float(err(naive).mean())))
    by_count={k:float(np.average([r[k] for r in results],weights=[r['test_calls'] for r in results]))
              for k in ['learned_error','center_error','pooled_error']}
    out=dict(families=results,calls=sum(r['test_calls'] for r in results),**by_count)
    print(out)
    Path('transfer.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':evaluate()
