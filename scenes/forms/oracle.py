"""Oracle silhouette fit, independent of prompt evaluation. Masks are never fed to generation."""
import json
import numpy as np
import cv2
from pathlib import Path
from fit import read,raster

def warp(grids,z):
    g=np.einsum('i,ijkc->jkc',np.r_[.76,z],grids)
    dx=np.abs(g[:,1:]-g[:,:-1])
    dy=np.abs(g[1:]-g[:-1])
    bound=11*(np.maximum(dx[1:],dx[:-1])+np.maximum(dy[:,1:],dy[:,:-1])).max()
    return (g*min(1,.86/max(1e-5,bound))).astype('f')

def sample(grid):
    # Match texture-coordinate sampling in the browser at lower resolution.
    return cv2.remap(grid,U*11,V*11,cv2.INTER_LINEAR)

def score(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))

def fit(m,target,grids,initial):
    z=np.zeros(5)
    best=initial
    for step in [1.5,.75]:
        for i in range(5):
            test=z.copy()
            start=z[i]
            for k in [1,-1]:
                test[i]=np.clip(start+k*step,-2.2,2.2)
                g=sample(warp(grids,test))
                mask=cv2.remap(m,(U+g[:,:,0])*63,(V+g[:,:,1])*63,cv2.INTER_LINEAR)
                s=score(mask,target)
                if s>best:
                    best=s
                    z=test.copy()
                test[i]=z[i]
    return best

U,V=np.meshgrid(np.linspace(0,1,64,dtype='f'),np.linspace(0,1,64,dtype='f'))
def main():
    bank=json.loads(Path('shapes.json').read_text())
    validation=read('val')
    rng=np.random.default_rng(466)
    rows=[]
    keys=sorted(bank)
    for k,name in enumerate(keys):
        controls=bank[keys[(k+31)%len(keys)]]
        items=validation[name]
        rng.shuffle(items)
        views=[]
        for j,r in enumerate(bank[name]):
            import base64
            pic=cv2.imdecode(np.frombuffer(base64.b64decode(r['texture']),np.uint8),-1)
            m=(cv2.resize(pic[:,:,3],(64,64))>=128).astype('uint8')
            def grids(row):return np.array(row['grids']).reshape(6,12,12,2)/2048
            views.append((m,grids(r),grids(controls[j])))
        for item in items[:25]:
            target=raster(item,64)
            best,j,flip=max((score(m,target[:,::-1] if f else target),j,f)
                            for j,(m,_,__) in enumerate(views) for f in (False,True))
            m,g,other=views[j]
            t=target[:,::-1].copy() if flip else target
            fitted=fit(m,t,g,best)
            placebo=fit(m,t,other,best)
            rows.append(dict(category=name,image=item['image_id'],annotation=item['id'],
                             source=bank[name][j]['id'],base=best,own=fitted,other=placebo))
    Path('oracle.json').write_text(json.dumps(rows)+'\n')
    result=dict(n=len(rows),categories=len(keys))
    for key in ['base','own','other']:
        result[key]=float(np.mean([r[key] for r in rows]))
    for key in ['base','other']:
        # Resample categories, weighting those with fewer test masks by sample count.
        delta=np.array([sum(r['own']-r[key] for r in rows if r['category']==k) for k in keys])
        n=np.array([sum(r['category']==k for r in rows) for k in keys])
        ids=rng.integers(len(keys),size=(5000,len(keys)))
        result['gain_over_'+key]=np.percentile(delta[ids].sum(1)/n[ids].sum(1),[2.5,97.5]).tolist()
    Path('shape_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
