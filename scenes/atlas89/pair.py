"""Evaluate placement without penalizing left-right reflection or a common zoom."""
import numpy as np
from plan import read,save
from manifest import METHODS
def feature(x,y):
    a,b=np.array(x),np.array(y)
    d=max(a[2],b[2],.0001)
    return np.array([abs(a[0]-b[0])/d,(a[1]-b[1])/d,np.log(max(a[2],.0001)/max(b[2],.0001))])

def box(b,edges=False):
    x,y,w,h=b
    if edges:w-=x;h-=y
    return [x+w/2,y+h/2,max(w,h)]

def score(phi,truth):
    e=abs(phi-truth)
    return dict(delta=e.round(5).tolist(),error=round(float(np.linalg.norm(e)),5),
                close=bool(max(e[:2])<=.35 and e[2]<=np.log(2)))

def audit():
    ps=read('natural')
    detections=read('natural_boxes')
    out={}
    for m in METHODS:
        plans=read('natural_'+m) if m!='reference' else {}
        rows=out[m]={}
        for i,q in enumerate(ps):
            gold=feature(*map(box,q['boxes']))
            for j in (0,1):
                k=f'{i:02d}-{j}'
                row=rows[k]=dict(truth=gold.round(5).tolist())
                found=[detections[m+'/'+k][c] for c in q['pair']]
                if min(r[0] for r in found)>=.5:
                    row['detected']=score(feature(*(box(r[1],True) for r in found)),gold)
                if k in plans:
                    matches=[[l for l in plans[k]['layers'] if l['kind']==c] for c in q['pair']]
                    if all(len(x)==1 for x in matches):
                        row['planned']=score(feature(*[[x[0][f] for f in ('x','y','extent')] for x in matches]),gold)
    save('pairs',out)
if __name__=='__main__':audit()
