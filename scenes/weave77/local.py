"""Measure surviving detail relative to the registered inputs, before scene effects."""
from pathlib import Path
import numpy as np,sys
from plan import read,save
from report import interval
from weave import registered,reconstruct,Weave,METHODS,cv,gray
from phase import transfer
from alloy import material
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
    e=Weave()
    rows=[]
    for g in ['fresh','natural']:
        ps=read('holdout' if g=='fresh' else g)
        logs=read(g+'_weave')
        for k,v in sorted(logs.items()):
            p=e.plan(ps[int(k[:2])]['text'],v['seed'])
            for j,q in enumerate(p['layers']):
                if 'figure' in q:continue
                op=q['quilt']
                assert v['layers'][j]['quilt']==op
                joint,mask,x,y,_=material(e.lib,q)
                d=dict(joint=stats(joint,mask,[x,y]))
                t,m,r=registered(e.lib,q)
                for name in METHODS[1:]:
                    z,_,_=reconstruct(t,m,r,{**op,'method':name})
                    d[name]=stats(z,m,t[:1] if name=='anchor' else t)
                d['phase']=stats(transfer(t,m,r),m,t)
                rows.append(dict(group=g,key=k,layer=j,values=d))
        print(g,len(rows),flush=True)
    save('local_rows',rows)
def report():
    rows=read('local_rows')
    assert len(rows)==len(read('objects_scored')['rows'])
    out={}
    for m in METHODS+['phase']:
        v=np.array([r['values'][m] for r in rows])
        n,a,b,s=v.sum(0)
        out[m]=dict(patches=int(n),corr95=round(float(a/n),5),corr995=round(float(b/n),5),
            mean=round(float(s/n),5),covered=int((v[:,0]>0).sum()),
            median95=round(float(np.median(v[v[:,0]>0,1]/v[v[:,0]>0,0])),5))
    print(out);save('local',out)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
