"""Class-balanced post-hoc ranking diagnostic. Never read by the renderer."""
import numpy as np,json
from pathlib import Path
from report import read,interval
def audit():
    rows=read('plate_scores')
    grouped={}
    for k,r in sorted(rows.items()):grouped.setdefault(r['kind'],[]).append(r)
    assert len(grouped)==79
    out={'n':len(rows),'classes':len(grouped)}
    for t in ('ink','mask'):
        def hit(r):return int(r[t+'_rank']==1)
        def best(rr,key):return np.mean([hit(r) for r in sorted(rr,key=key,reverse=True)[:5]])
        def summary(rr):
            return [np.mean([hit(r) for r in rr]),best(rr,lambda r:r['quality']),
                    best(rr,lambda r:r['score']),best(rr,lambda r:r['quality']+.92*r['score'])]
        data=np.array([summary(rr) for rr in grouped.values()])
        ids=np.arange(len(data))
        out[t]=dict(hits=sum(map(hit,rows.values())),classes_with_zero=sum(not any(map(hit,rr)) for rr in grouped.values()),
            all_quality_shape_combined=data.mean(0).round(5).tolist(),
            shape_minus_all=interval(data[:,2]-data[:,0],ids),
            combined_minus_quality=interval(data[:,3]-data[:,1],ids))
    return out
if __name__=='__main__':
    x=audit()
    Path('audit.json').write_text(json.dumps(x,indent=2)+'\n')
    print(x)
