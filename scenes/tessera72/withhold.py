"""Can the learned subspaces represent an unseen object in the same view? Diagnostic only."""
import sys,random
from unittest.mock import patch
import numpy as np,cv2 as cv
from fit import S,fit,Bank,raw,paths,distance,extend
from tessera import unpack
from plan import save,read
from report import interval

def quadrants(cov,box):
    x,y,w,h=box
    if w==S:return [(0,0,S//2,S),(S//2,0,S//2,S)]
    return [(x,0,w,S//2),(x,S//2,w,S//2)]

def target(lib,k,mean):
    m=paths(lib.get(k)['outline'])>0
    lum=cv.cvtColor(extend(raw(lib,k),m),cv.COLOR_BGR2YCrCb)
    lum[:,:,0]-=128
    a=cv.resize(np.dstack([np.clip(distance(m),-16,16)*5,lum]),(S,S),interpolation=cv.INTER_AREA)
    return min([a,a[:,::-1]],key=lambda v:np.square(v[:,:,0]-mean[:,:,0]).sum())

def measure(parts,a):
    avg=parts[0]
    fg=a[:,:,0]>0
    w=np.ones_like(a)
    w[:,:,1:]*=fg[:,:,None]
    pred=avg.copy()
    if len(parts)>1:
        design=np.stack([(b*w).ravel() for b in parts[1:]],axis=1).astype('d')
        t=np.linalg.lstsq(design,((a-avg)*w).ravel(),rcond=1e-7)[0].clip(-2.5,2.5)
        for z,c in zip(parts[1:],t):pred+=z*c
    got=pred[:,:,0]>0
    return np.round([np.sqrt(np.square((a-pred)*w).sum()/w.sum()),
                     (got&fg).sum()/max(1,(got|fg).sum()),
                     np.sqrt(np.square((a-pred)[:,:,1][fg]).mean())],6).tolist()

def test():
    lib=Bank()
    rng=random.Random(721863)
    rows=[]
    for kind,views in sorted(lib.db.items()):
        for j,v in enumerate(views):
            samples=v['samples']
            if len(samples)!=7:continue
            k=rng.choice(sorted(samples))
            train=dict(samples={i:t for i,t in samples.items() if i!=k})
            info,p=unpack(fit(lib,train))
            with patch('fit.children',quadrants):
                _,q=unpack(fit(lib,train))
            assert int(k) not in info['ids'] and np.array_equal(p[:2],q[:2])
            a=target(lib,int(k),p[0])
            scores={m:measure(u,a) for m,u in [('mean',p[:1]),('root',p[:2]),('fixed',q),('learned',p)]}
            rows.append(dict(kind=kind,view=j,test=int(k),training=info['ids'],scores=scores))
        if len(rows) and len(rows)%30==0 and len(views[0]['samples'])==7:print(len(rows),flush=True)
    save('held_rows',rows)

def report():
    rows=read('held_rows')
    _,g=np.unique([r['kind'] for r in rows],return_inverse=True)
    out=dict(n=len(rows),classes=int(g.max()+1),metrics={})
    for i,label in enumerate(['joint_rmse','mask_iou','luma_rmse']):
        values={m:np.array([r['scores'][m][i] for r in rows]) for m in rows[0]['scores']}
        out['metrics'][label]=dict(mean={m:round(float(v.mean()),6) for m,v in values.items()},
                     learned_minus={m:interval(values['learned']-v,g) for m,v in values.items() if m!='learned'})
    save('held',out)
    print(out)
if __name__=='__main__':
    if '--report' not in sys.argv:test()
    report()
