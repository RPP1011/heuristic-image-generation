"""Estimate discrete spatial likelihoods and the L0 → RGB decoder on discovery images only."""
from pathlib import Path
import numpy as np
import json
OUT=Path('round3/structure')
DIR=[(y,x) for y in [-1,0,1] for x in [-1,0,1] if y or x]
def ids(i):
    with np.load(f'cache/{i}.npz') as f:return f['a168'],f['b168']
def centers(z):
    """Cluster context IDs by their smoothed distribution of other nearby IDs."""
    rng=np.random.default_rng(761)
    p=np.sqrt(z)
    c=p[rng.choice(len(p),64,replace=False)]
    for _ in range(12):
        labels=(p@c.T).argmax(1)
        rows=labels.argsort()
        vals,start=np.unique(labels[rows],return_index=True)
        sums=np.add.reduceat(p[rows],start,axis=0)
        c[vals]=sums/np.linalg.norm(sums,axis=1,keepdims=True)
    return labels
def build():
    train=json.load(open('groups.json'))['discover']
    a,b=[np.asarray(q,dtype='i') for q in zip(*(ids(i) for i in train))]
    prior=np.bincount(a.ravel(),minlength=992)+1;prior=prior/prior.sum()
    parts={'prior':prior.astype('f')}
    for level,(src,k) in enumerate([(a,992),(b,2000)]):
        # Source center (iy,ix) on a fine grid matches b[iy-2,ix-2] at L1.
        target=a if not level else a[:,2:-2,2:-2]
        n=src.shape[1];hist=[]
        for dy,dx in DIR:
            count=np.zeros((k,992),'i')
            for dist in (5,8,11):
                u,v=dist*dy,dist*dx
                y,x=max(0,-u),max(0,-v)
                h,w=n-abs(u),n-abs(v)
                q=target[:,y:y+h,x:x+w];s=src[:,y+u:y+u+h,x+v:x+v+w]
                count+=np.bincount((992*s+q).ravel(),minlength=k*992).reshape(k,992).astype('i')
            hist.append(count)
        hist=np.stack(hist)
        pooled=hist.sum(0)
        q=((pooled+1800*prior)/(pooled.sum(1,keepdims=True)+1800)).astype('f')
        g=centers(q)
        order=g.argsort();used,start=np.unique(g[order],return_index=True)
        groups=np.zeros((8,64,992),'f')
        groups[:,used]=np.add.reduceat(hist[:,order],start,axis=1)
        dist=(groups+2000*prior)/(groups.sum(2,keepdims=True)+2000)
        nondir=(groups.sum(0)+16000*prior)/(groups.sum((0,2))[:,None]+16000)
        parts[f'base{level}']=np.log(q/prior).astype('e')
        parts[f'delta{level}']=np.log(dist/nondir).astype('e')
        parts[f'g{level}']=g.astype('i')
        print('context',level,'groups',len(used),'pairs',hist.sum(),flush=True)
    from round3.shared import target
    # Average clean 12x12 patches associated with each L0 ID.
    rgb=np.zeros((992,432),'d')
    cnt=np.bincount(a.ravel(),minlength=992)
    for i,words in zip(train,a):
        y=target(i)
        p=np.lib.stride_tricks.sliding_window_view(y,(12,12),axis=(0,1))[::3,::3]
        p=p.transpose(0,1,3,4,2).reshape(-1,432)
        order=np.argsort(words.ravel())
        idx,start=np.unique(words.ravel()[order],return_index=True)
        rgb[idx]+=np.add.reduceat(p[order],start,axis=0,dtype='f')
    parts['rgb']=(rgb/np.maximum(cnt[:,None],1)).astype('f')
    np.savez_compressed(OUT/'structure.npz',**parts)
if __name__=='__main__':build()
