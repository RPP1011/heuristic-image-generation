"""Masked compact-color prediction using visible feature rings only."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
import cv2, time, json, itertools
from pathlib import Path
from functools import lru_cache
from round3.shared import cases, load_case, target
from encode_cpu import D

ROOT=Path(__file__).resolve().parent
RANKS={"mean10":[4,3,3],"mean24":[8,8,8],"color54":[6]*9,"primary":[6]*9}
START=time.monotonic()
def log(*args):print(round(time.monotonic()-START,1), *args, flush=True)
cv2.setNumThreads(1)
@lru_cache(None)
def boundary(r):
    # Top, bottom, left, right, in increasing tangential coordinate.
    t=np.arange(-r+1,r)
    a=np.full_like(t,-r)
    return np.stack([a,-a,t,t]),np.stack([t,t,a,-a])

def extract(case,y,x):
    assert y%3==x%3==0
    cy,cx=y//3+4,x//3+4
    for r in range(8,15):
        m,n=boundary(r)
        if case['valid'][cy+m,cx+n].all():break
    result=[]
    for radius in [r,r+2]:
        m,n=boundary(radius)
        assert (cy+m).min()>=0 and (cx+n).min()>=0
        assert (cy+m).max()<53 and (cx+n).max()<53
        assert case['valid'][cy+m,cx+n].all()
        result.append(case['z'][cy+m,cx+n])
    return result

def collect():
    ids=list(cases('discover'))
    assert len(ids)==1280
    inp=[];truth=[];rows=set()
    for j,(i,y,x) in enumerate(ids):
        case=safe_case(i,y,x)
        p=extract(case,y,x)
        inp.append(p)
        a=target(i)[y:y+36,x:x+36].astype('f')
        truth.append(a.reshape(12,3,12,3,3).mean((1,3)))
        rows.add(i)
        if (j+1)%160==0:log('cases',j+1)
    assert len(rows)==320
    # Ranges are over spatial lattice steps, quantization happens later.
    sizes=np.array([k[0].shape[1] for k in inp])
    arrays={f'r{r}_{j}':np.stack([p[j] for p,s in zip(inp,sizes) if s==r])
            for r in np.unique(sizes) for j in [0,1]}
    np.savez(ROOT/'train.tmp.npz',sizes=sizes,ids=ids,out=np.stack(truth),**arrays)
    log('cache complete',np.unique(sizes,return_counts=True))

def safe_case(i,y,x):
    # Reuse cached cases if available. The fallback retains only needed channels.
    from round3.shared import cache,valid,source,bounds
    from prequant import prequant
    if (cache/f'{i}_{y}_{x}.npz').exists():return load_case(i,y,x)
    a=source(i).copy()
    a[slice(*bounds(y)),slice(*bounds(x))]=127
    return dict(z=prequant(a,168),valid=valid(y,x))

@lru_cache(None)
def color_matrix(bits):
    return ((1<<np.array(bits))-1).astype('f')

@lru_cache(None)
def basis():
    return np.linalg.pinv(D['w'].astype('d')).astype('f')

def encode_ring(z,method):
    bits=RANKS[method];L=len(bits)
    scale=color_matrix(tuple(bits))
    q=np.rint((z[...,62:62+L]+4)*scale/8)*8/scale-4
    v=(q*D['sig'][:L]+D['off'][:L])
    if method=='primary':
        # Approximate orientation masses by inverting the PCA coordinates,
        # squaring positive root histograms and summing over 16 patch cells.
        root=(z[...,:62]-D['b']).reshape(-1,62)@basis()
        h=np.sqrt((np.maximum(root,0).reshape(-1,16,8)**2).sum(1)).clip(0,1)
        grad=np.rint(h*15).reshape(*z.shape[:-1],8)/15
        v=np.concatenate([v,grad],-1)
    # Overlap-weighted means over eight equal intervals on each side.
    n=v.shape[2]
    lo=np.linspace(0,n,9,dtype='f')
    t=np.arange(n,dtype='f')
    mix=(np.minimum(lo[1:,None],t+1)-np.maximum(lo[:-1,None],t)).clip(0)*8/n
    return mix@v

def descriptor(rings,k):
    a=np.stack([encode_ring(r,k) for r in rings],axis=1)
    mu=a[:,0,:,:,:3].mean((1,2))
    a[...,:3]-=mu[:,None,None,None,:]
    y,u,v=(mu*50).T
    avg=np.stack([y+2*v/9+u/4,y+2*v/9-u/4,y-4*v/9],1)
    return a,avg

def transform(a,y,fy,fx,tr):
    # Opponent color, top-minus-bottom and left-minus-right contrasts, then orientations.
    b=a.copy()
    def orient(order):
        if b.shape[-1]>9:b[...,9:]=np.take(b[...,9:],order%8,axis=-1)
    k=np.arange(8)
    if fy:
        b=b[:,:,[1,0,2,3]].copy()
        b[:,:,2:4]=b[:,:,2:4,::-1].copy()
        b[...,3:6]*=-1
        orient(-k)
        y=y[:,::-1]
    if fx:
        b=b[:,:,[0,1,3,2]].copy()
        b[:,:,:2]=b[:,:,:2,::-1].copy()
        b[...,6:9]*=-1
        orient(4-k)
        y=y[:,:,::-1]
    if tr:
        b=b[:,:,[2,3,0,1]].copy()
        if b.shape[-1]>=9:b[...,3:9]=b[...,[6,7,8,3,4,5]]
        orient(2-k)
        y=y.transpose(0,2,1,3)
    return b.reshape(len(b),-1),y.reshape(len(b),-1)

def fit(data,method):
    size=data['sizes'];out=data['out']
    xx=[];yy=[]
    for r in np.unique(size):
        v,avg=descriptor([data[f'r{r}_{j}'] for j in [0,1]],method)
        yy.append(out[size==r]-avg[:,None,None,:])
        xx.append(v)
    v=np.concatenate(xx)
    residual=np.concatenate(yy)
    z,t=zip(*(transform(v,residual,*sym) for sym in itertools.product([False,True],repeat=3)))
    x=np.concatenate(z);y=np.concatenate(t)
    mu=x.mean(0,dtype='d').astype('f')
    m=y.mean(0,dtype='d').astype('f')
    x-=mu;y-=m
    denom=np.maximum((np.square(x).mean(0,dtype='d')**.5).astype('f'),.05)
    x/=denom
    gram=x.T@x;rhs=x.T@y
    gram.flat[::len(gram)+1]+=.5*np.trace(gram)/len(gram)
    w=np.linalg.solve(gram.astype('d'),rhs.astype('d')).astype('f')/denom[:,None]
    b=m-mu@w
    assert np.isfinite(w).all()
    return w,b

def train():
    collect()
    return fit_cache()

def fit_cache():
    with np.load(ROOT/'train.tmp.npz') as data:
        assert np.array_equal(data['ids'],cases('discover'))
        models={}
        for k in RANKS:
            w,b=fit(data,k);models[k+'_w']=w;models[k+'_b']=b
            log(k,'fit',w.shape)
        np.savez(ROOT/'weights.npz',**models)
    get_weights.cache_clear()

@lru_cache(None)
def get_weights():
    return dict(np.load(ROOT/'weights.npz'))

def infer(rings,method):
    params=get_weights()
    features,avg=descriptor([r[None] for r in rings],method if method!='flat' else 'color54')
    if method=='flat':
        z=np.broadcast_to(avg[0],(36,36,3))
    else:
        p=features.ravel()@params[method+'_w']+params[method+'_b']
        z=cv2.resize(p.reshape(12,12,3),(36,36),interpolation=cv2.INTER_CUBIC)+avg[0]
    return np.rint(z.clip(0,255)).astype('uint8')

def predict(case,y,x):
    """Return the primary 36 × 36 RGB uint8 prediction for one masked case."""
    return infer(extract(case,y,x),'primary')

def test(split='validate'):
    ids=cases(split)
    assert not {i for i,y,x in ids}&{i for i,y,x in cases('discover')}
    preds={k:[] for k in [*RANKS,'flat']}
    for i,y,x in ids:
        a=safe_case(i,y,x)
        p=extract(a,y,x)
        for k in preds:preds[k].append(infer(p,k))
    fn='predictions.npz' if split=='validate' else f'{split}.npz'
    np.savez_compressed(ROOT/fn,cases=ids,**{k:np.stack(v) for k,v in preds.items()})
    log(fn,len(ids))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit',action='store_true')
    parser.add_argument('--split',choices=['validate','confirm'],default='validate')
    args=parser.parse_args()
    if args.refit:train()
    test(args.split)
