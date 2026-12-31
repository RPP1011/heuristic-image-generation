"""Attribute failures to subject coverage and test changes conditional on the fixed scene."""
from plan import read,save
from report import interval
from manifest import METHODS
import numpy as np

def study(g):
    broad=g=='fresh'
    ps=read('holdout' if broad else g)
    scores={(r['method'],r['key']):r for r in read(g+'_scores')}
    boxes=read(g+'_boxes')
    plans=read(g+'_joint')
    keys=sorted(plans)
    cats={k:{l['kind'] for l in v['layers']} for k,v in plans.items()}
    wanted={k:set(boxes['joint/'+k]) for k in keys if 'joint/'+k in boxes}
    groups={'all':keys,
        'empty':[k for k in keys if not plans[k]['layers']],
        'explicit':[k for k in keys if any(l['word'] for l in plans[k]['layers'])],
        'unmatched':[k for k in keys if not any(l['word'] for l in plans[k]['layers'])],
        'all_planned':[k for k,t in wanted.items() if t<=cats[k]],
        'missing_plan':[k for k,t in wanted.items() if not t<=cats[k]]}
    if broad:
        for name in ['parti','coco']:groups[name]=[k for k in keys if ps[int(k[:2])]['group']==name]
    else:
        groups['people']=keys[48:]
        groups['things']=keys[:48]
    out={}
    for name,group in groups.items():
        if not group:continue
        hit={m:np.array([scores[m,k]['rank']==1 for k in group],int) for m in METHODS}
        eligible=[k for k in group if k in wanted]
        def complete(m,k):return all(r[0]>=.5 for r in boxes[m+'/'+k].values())
        core=np.stack([hit[m] for m in METHODS[:-1]])
        r=out[name]=dict(n=len(group),eligible=len(eligible),hits={m:int(x.sum()) for m,x in hit.items()},
            complete={m:sum(complete(m,k) for k in eligible) for m in METHODS},
            any_cpu_hit=int(core.max(0).sum()),every_cpu_hit=int(core.min(0).sum()),
            any_cpu_complete=sum(any(complete(m,k) for m in METHODS[:-1]) for k in eligible))
        r['changes']={}
        for m in METHODS[1:-1]:
            delta=hit[m]-hit['joint']
            r['changes'][m]=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                interval=interval(delta,np.array([int(k[:2]) for k in group]),True,42 if broad else 24))
    out['strokes']={m:np.percentile([sum(x['counts']) for x in read(g+'_'+m).values()],[0,50,100]).tolist()
                  for m in ('fresco','detail')}
    return out
if __name__=='__main__':save('diagnosis',{g:study(g) for g in ('fresh','natural')})
