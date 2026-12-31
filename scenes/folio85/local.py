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
    from folio import engine
    from alloy import registration
    for m in ['ground','folio']:
        e=engine(m)
        for g in ['fresh','natural']:
            ps=read('holdout' if g=='fresh' else g)
            logs=read(g+'_'+m)
            for k,v in logs.items():
                p=e.plan(ps[int(k[:2])]['text'],v['seed'])
                assert [l['donors'] for l in p['layers']]==[l['donors'] for l in v['layers']]
                for j,q in enumerate(p['layers']):
                    if 'figure' in q:continue
                    joint,mask,x,y,_=material(lib,q)
                    if m=='folio':
                        from pigment import dye
                        joint=dye(joint,mask,q)
                    if q.get('mend'):
                        old=dict(q);old.pop('mend')
                        x,y=registration(lib,old)[:2]
                    rows.append(dict(group=g,key=k,layer=j,method=m,values=stats(joint,mask,[x,y])))
    save('local_rows',rows)
def report():
    rows=read('local_rows')
    out={}
    for m in ['ground','folio']:
        v=np.array([r['values'] for r in rows if r['method']==m])
        assert len(v)==sum(1 for g in ['fresh','natural'] for r in read(g+'_'+m).values() for q in r['layers'] if 'figure' not in q)
        n,a,b,s=v.sum(0)
        out[m]=dict(patches=int(n),corr95=round(float(a/n),5),corr995=round(float(b/n),5),
            mean=round(float(s/n),5),covered=int((v[:,0]>0).sum()),
            median95=round(float(np.median(v[v[:,0]>0,1]/v[v[:,0]>0,0])),5))
    print(out);save('local',out)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
