"""Use independent detections to measure whether a front/back flip reverses perspective cues."""
from plan import read,save
from manifest import METHODS
from report import interval
import numpy as np
def report():
    ps=read('focus')
    scores={(r['method'],r['key']):r for r in read('focus_scores')}
    det=read('focus_boxes')
    rows=[];out={}
    def cues(q):
        if min(v[0] for v in q)<.5:return
        a,b=[v[1] for v in q]
        area=lambda u:(u[2]-u[0])*(u[3]-u[1])
        return np.log(area(a)/area(b)),(a[3]-b[3])/1024
    for m in METHODS:
        measures=[]
        for i in range(0,len(ps),2):
            for seed in (0,1):
                keys=[f'{j:02d}-{seed}' for j in (i,i+1)]
                both=[]
                for k in keys:both.append(cues([det[m+'/'+k][n] for n in ps[i]['pair']]))
                margins=[scores[m,k]['action_margin'] for k in keys]
                assignment=int(sum(margins)>1e-6)+.5*int(abs(sum(margins))<=1e-6)
                visible=all(t is not None for t in both)
                size=visible and both[0][0]>0>both[1][0]
                floor=visible and both[0][1]>0>both[1][1]
                both_prefer=min(margins)>0
                q=dict(assignment=assignment,visible=int(visible),size=int(size),floor=int(floor),
                       reversal=int(size and floor),prefer=int(both_prefer),strict=int(visible and both_prefer))
                rows.append(dict(method=m,index=i//2,seed=seed,cues=both,margins=margins,**q))
                measures.append(q)
        out[m]={k:sum(r[k] for r in measures) for k in measures[0]}
        out[m]['intervals']={k:interval(np.array([r[k] for r in measures]),np.repeat(np.arange(16),2)) for k in measures[0]}
    save('depth_rows',rows);save('depth',out)
    print([(m,out[m]['assignment'],out[m]['reversal']) for m in METHODS])
if __name__=='__main__':report()
