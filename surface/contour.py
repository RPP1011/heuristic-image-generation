"""Learn a local inside/outside operation from rasterized programs."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter, binary_erosion, distance_transform_edt
from sklearn.tree import DecisionTreeRegressor
ROOT=Path(__file__).resolve().parent
G=ROOT.parent/'shoe_grammar'
Y,X=np.ogrid[:64,:64]

def render(disks):
    b=np.zeros((64,64),bool)
    for r,x,y in disks:
        if r>=0:b|=(X-x)**2+(Y-y)**2<=(int(r)+1)**2
    return b

def features(a):
    a=a.astype('f')
    out=[]
    for k in (3,7,13,21):
        u=uniform_filter(a,(1,k,k),mode='constant')
        out.append(np.rint(u*(k*k)))
        if k in (3,7,13):
            for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
                off=k//2
                p,q=[np.roll(u,(dy*i,dx*i),axis=(1,2)) for i in (-off,off)]
                # At the border use zero if the sampled center would wrap around.
                if dy:p[:,-off:]=0;q[:,:off]=0
                if dx==1:p[:,:,-off:]=0;q[:,:,:off]=0
                if dx==-1:p[:,:,:off]=0;q[:,:,-off:]=0
                out.extend([np.rint(v*k*k) for v in (np.minimum(p,q),np.maximum(p,q))])
    return np.stack([a,*out],axis=-1)

def fit(src,dst):
    rng=np.random.default_rng(7)
    f=[];y=[]
    for i in range(0,len(src),128):
        x=features(src[i:i+128])
        idx=np.where((x[:,:,:,10]>0)&(x[:,:,:,10]<49))
        z=rng.choice(len(idx[0]),min(len(idx[0]),3200),replace=False)
        ix=tuple(k[z] for k in idx)
        f.append(x[ix]);y.append(dst[i:i+128][ix])
    f=np.concatenate(f);y=np.concatenate(y)
    print('boundary samples',len(y),flush=True)
    tree=DecisionTreeRegressor(min_samples_leaf=120,max_leaf_nodes=512,random_state=71)
    tree.fit(f,y)
    t=tree.tree_
    return np.stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]],axis=1)

def predict(src,tree):
    out=[]
    for i in range(0,len(src),128):
        s=src[i:i+128]
        x=features(s)
        z=(x[:,:,:,10]>0)&(x[:,:,:,10]<49)
        f=x[z]
        ids=np.zeros(len(f),np.int32)
        k=np.arange(len(f))
        while len(k):
            left,right,j,th,_=tree[ids[k]].T
            nxt=np.where(f[k,j.astype(int)]<=th,left,right).astype(int)
            k=k[nxt>=0]
            ids[k]=nxt[nxt>=0]
        a=s.astype('f')
        a[z]=tree[ids,4]
        out.append(gaussian_filter(a,(0,.55,.55)))
    return np.concatenate(out)

def iou(a,b):
    return (a&b).sum((1,2))/(a|b).sum((1,2))

def boundary(a,b):
    p=a^binary_erosion(a)
    q=b^binary_erosion(b)
    return float((distance_transform_edt(~q)[p].mean()+distance_transform_edt(~p)[q].mean())/2)

def run():
    db=np.load(G/'masks.npz')
    s=db['split']
    y=np.unpackbits(db['bits'],axis=2).astype(bool)
    x=np.stack([render(row) for row in np.load(G/'disks.npy').tolist()])
    tree=fit(x[s<8],y[s<8])
    val=s==8;test=s==9
    out=predict(x[s>=8],tree)
    thresholds=np.arange(.30,.711,.025)
    def select(v):
        return max((float(iou(v>=t,y[val]).mean()),round(float(t),3)) for t in thresholds)
    base=max((*select(gaussian_filter(x[val].astype('f'),(0,z,z))),z)
             for z in (.5,.8,1.,1.25,1.5,1.75,2.,2.5))
    _,t=select(out[s[s>=8]==8])
    np.savez_compressed('join.npz',tree=tree,t=t,sigma=base[2],gt=base[1])
    result=dict(sigma=base[2],fixed_threshold=base[1],learned_threshold=t)
    preds=[x[test],gaussian_filter(x[test].astype('f'),(0,base[2],base[2]))>=base[1],out[s[s>=8]==9]>=t]
    scores=[]
    for name,b in zip(['union','blur','learned'],preds):
        score=iou(b,y[test])
        scores.append(score)
        result[name]=dict(iou=float(score.mean()),edge_px=float(np.mean([boundary(a,v) for a,v in zip(b,y[test])])))
    diff=scores[2]-scores[1]
    result['win_rate']=float((diff>0).mean())
    result['paired_ci']=np.percentile(np.random.default_rng(2).choice(diff,(2000,len(diff))).mean(1),[2.5,97.5]).tolist()
    print(result)
    Path('contour_scores.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed('heldout.npz',bits=np.packbits(preds,axis=-1))
if __name__=='__main__':run()
