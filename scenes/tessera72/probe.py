"""Evaluate independent and coupled draws on exactly the same isolated objects."""
from pathlib import Path
import numpy as np,sys,json
import isolate
arms=['independent','coupled']
def build():
    import cv2 as cv
    from tessera import Tessera,decode
    from coupling import couple
    from alloy import raw,paths,gray,extend
    from parts import Bank
    from plan import read,save
    from copy import deepcopy
    lib=Bank()
    ids=sorted({int(k) for vv in lib.db.values() for v in vv for k in v['samples']})
    def descriptor(z,m):
        d=cv.resize(gray(extend(z,m)),(24,24),interpolation=cv.INTER_AREA).ravel()
        d-=d.mean()
        return d/max(.001,np.linalg.norm(d))
    bank=np.stack([descriptor(raw(lib,k),paths(lib.get(k)['outline'])>0) for k in ids])
    bank=np.vstack([bank,bank.reshape(-1,24,24)[:,:,::-1].reshape(len(ids),-1)])
    src=read('objects_scored');e=Tessera()
    prompts=dict(fresh=read('holdout'),natural=read('natural'))
    logs={g:read(g+'_tessera') for g in prompts}
    prev=None
    for i,r in enumerate(src['rows']):
        g,k,j=r['group'],r['key'],r['layer']
        if (g,k)!=prev:
            row=prompts[g][int(k[:2])]
            p=e.plan(row['text'],row['seeds'][int(k[-1])])
            prev=g,k
        base=p['layers'][j];ratio=logs[g][k]['layers'][j]['ratio']
        assert base['tree']['key']==r['model']
        for arm in arms:
            q=deepcopy(base)
            couple(q,arm)
            z,m,_=decode(e.lib,q)
            sim=np.maximum(*np.split(bank@descriptor(z,m),2))
            winner=int(sim.argmax())
            r['scores'][arm]=dict(nearest=ids[winner],similarity=round(float(sim[winner]),6),
              rank=int(1+np.sum(sim>max(sim[ids.index(o)] for o in r['ids']))),values=q['tree']['shape'])
            if r['category'] is None:continue
            canvas=np.full((256,256,3),231,np.uint8)
            h=max(1,round(214*min(1,1/ratio)));w=max(1,round(214*min(1,ratio)))
            x=(256-w)//2;y=(256-h)//2
            canvas[y:y+h,x:x+w]=cv.resize(np.where(m[:,:,None],z,231).astype('uint8'),(w,h))
            assert cv.imwrite('isolated/'+str(i)+'_'+arm+'.png',canvas)
        assert r['scores']['coupled']['values'][:1]==r['scores']['independent']['values'][:1]
    save('objects',src)
    print('PROBE',len(src['rows']))
if __name__=='__main__':
    if 'build' in sys.argv:build()
    if 'evaluate' in sys.argv:
        isolate.arms=arms
        isolate.evaluate()
