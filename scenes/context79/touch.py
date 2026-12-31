"""Exploratory contact check on depicted actions. Never used in selection."""
from context import METHODS,engine
from gesture import prop_layer
from plan import read,save
import numpy as np
# Choose actions for which touching the object is typical. The named prop can be
# an imperfect match for the smaller part the person would actually touch.
tests=[('fresh',21,'spoon','hand'),('fresh',65,'skateboard','foot'),
       ('natural',24,'banana','hand'),('natural',26,'donut','hand'),
       ('natural',30,'tennis racket','hand'),('natural',31,'carrot','hand'),
       ('natural',32,'skateboard','foot'),('natural',35,'snowboard','foot'),
       ('natural',40,'baseball bat','hand'),('natural',41,'skateboard','foot'),
       ('natural',42,'skis','foot'),('natural',44,'skateboard','foot')]
def measure():
    out={}
    for m in METHODS:
        e=engine(m);rows=[]
        for group,i,kind,limb in tests:
            q=read('holdout' if group=='fresh' else group)[i]
            for j,seed in enumerate(q['seeds']):
                p=e.plan(q['text'],seed)
                props=[l for l in p['layers'] if l['kind']==kind]
                actors=[l for l in p['layers'] if 'figure' in l]
                distances=[]
                for l in props:
                    _,a,x,y=prop_layer(e.lib,l)
                    v,u=np.where(a>.5)
                    xy=np.column_stack([x+u,y+v])
                    xy=xy[((xy>=0)&(xy<1024)).all(1)]
                    if not len(xy):continue
                    for r in actors:
                        joints=np.array(r['figure']['xy'])
                        for point in joints[[5,6] if limb=='hand' else [11,12]]:
                            distances.append(np.sqrt(np.min(((xy-point)**2).sum(1)))/(1024*r['extent']))
                rows.append(dict(group=group,index=i,seed=j,prop=kind,limb=limb,
                                 distance=round(float(min(distances)),6) if distances else None))
        d=[v['distance'] for v in rows if v['distance'] is not None]
        out[m]=dict(rows=rows,eligible=len(d),near=sum(x<=.05 for x in d),median=float(np.median(d)) if d else None)
        print(m,len(d),out[m]['near'],out[m]['median'])
    save('touch',out)
if __name__=='__main__':measure()
