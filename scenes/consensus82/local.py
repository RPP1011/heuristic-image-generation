"""Measure surviving detail relative to the registered inputs, before scene effects."""
from pathlib import Path
import numpy as np,sys
from plan import read,save
from report import interval
from alloy import material,gray
from parts import Bank
def tiles(z):
    # Non-overlapping 12 px windows in the common 192 x 192 frame.
    return z.reshape(16,12,16,12).transpose(0,2,1,3).reshape(-1,144).astype('f')
def stats(im,m,donors):
    use=tiles(m).mean(1)>=.85
    x=tiles(gray(im));x-=x.mean(1,keepdims=True)
    use&=x.std(1)>=5
    y=np.stack([tiles(gray(a)) for a in donors]);y-=y.mean(2,keepdims=True)
    sims=(x*y).sum(2)/np.maximum(1,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=2))
    r=sims.max(0)[use]
    return [int(len(r)),int((r>=.95).sum()),int((r>=.995).sum()),round(float(r.sum()),6)]
def run():
    lib=Bank()
    rows=[]
    for g in ['fresh','natural']:
        ps=read('holdout' if g=='fresh' else g)
        logs=read(g+'_enact')
        records={m:read(g+'_'+m) for m in ('enact','ranked','anchor','consensus')}
        for k,v in sorted(logs.items()):
            for j,q in enumerate(v['layers']):
                if 'figure' in q:continue
                d={}
                for m,r in records.items():
                    l=r[k]['layers'][j]
                    joint,mask,x,y,_=material(lib,l)
                    d[m]=stats(joint,mask,[x,y])
                rows.append(dict(group=g,key=k,layer=j,values=d))
        print(g,len(rows),flush=True)
    save('local_rows',rows)
def report():
    rows=read('local_rows')
    assert len(rows)==sum(1 for g in ['fresh','natural'] for r in read(g+'_enact').values() for q in r['layers'] if 'figure' not in q)
    out={}
    for m in ['enact','ranked','anchor','consensus']:
        v=np.array([r['values'][m] for r in rows])
        n,a,b,s=v.sum(0)
        out[m]=dict(patches=int(n),corr95=round(float(a/n),5),corr995=round(float(b/n),5),
            mean=round(float(s/n),5),covered=int((v[:,0]>0).sum()),
            median95=round(float(np.median(v[v[:,0]>0,1]/v[v[:,0]>0,0])),5))
    print(out);save('local',out)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
