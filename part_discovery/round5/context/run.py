"""Anonymous local parts via oriented gradients and photo-balanced discrimination."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import time, argparse
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
T=time.monotonic()
K=320
RANK=124
BATCH=512

def log(*args):
    print(round(time.monotonic()-T,1),*args,flush=True)

@lru_cache(None)
def lookup():
    # Quantize signed central differences to unsigned circular orientation votes.
    dy,dx=np.mgrid[-255:256,-255:256]
    angle=(np.arctan2(dy,dx)*8/np.pi)%8
    strength=np.hypot(dx,dy)
    bins=np.arange(8)
    distance=np.abs(angle[...,None]-bins)
    vote=(strength[...,None]*np.maximum(1-np.minimum(distance,8-distance),0)).astype('f')
    tent=np.maximum(1-np.abs((np.arange(40)+.5)/8-(np.arange(5)[:,None]+.5)),0)
    tent=(tent/tent.sum(1,keepdims=True)).astype('f')
    return vote.reshape(-1,8),tent

def reference_hist(a):
    assert a.shape[1:]==(40,40) and a.dtype==np.uint8
    vote,tent=lookup()
    n=len(a)
    # Edge-replicated differences and trilinear voting over angle, y, x.
    x=np.pad(a.astype(np.int32),((0,0),(1,1),(1,1)),mode='edge')
    idx=(x[:,2:,1:-1]-x[:,:-2,1:-1]+255)*511
    idx+=x[:,1:-1,2:]-x[:,1:-1,:-2]+255
    histogram=tent@vote[idx].reshape(n,40,320)
    h=(tent@histogram.reshape(n*5,40,8)).reshape(n,25,8)
    return h

@lru_cache(None)
def accelerated():
    import ctypes
    path=ROOT/'votes.so'
    if not path.exists():return None
    fun=ctypes.CDLL(str(path)).hist
    fun.restype=None
    fun.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    return fun

def hist(a):
    fun=accelerated()
    if fun is None:return reference_hist(a)
    a=np.ascontiguousarray(a)
    h=np.empty((len(a),25,8),dtype='f')
    fun(a.ctypes.data,len(a),h.ctypes.data)
    return h

def features(a):
    assert a.shape[1:]==(40,40) and a.dtype==np.uint8
    _,tent=lookup()
    n=len(a)
    h=hist(a)
    # The same denominator in each cell combines local energy with a window floor.
    power=(h*h).sum(2,keepdims=True)
    h/=np.sqrt(power+.12*power.mean(1,keepdims=True)+4.)
    np.minimum(h,.64,out=h)
    light=(tent@a.astype('f')@tent.T).reshape(n,25)
    light-=light.mean(1,keepdims=True)
    light/=np.sqrt((light*light).mean(1,keepdims=True)+64.)
    return np.concatenate([h.reshape(n,-1),.22*light],axis=1)

def unit(a):
    return a/np.sqrt(np.maximum(np.einsum('ij,ij->i',a,a),1.e-12))[:,None]

def extract(a):
    x=np.empty((len(a),225),dtype='f')
    for j in range(0,len(a),BATCH):
        x[j:j+BATCH]=features(a[j:j+BATCH])
    return x

def transform(state,raw):
    return unit((raw-state['mean'])@state['proj'])

def best(z,bank,second=False):
    ids=np.empty(len(z),dtype=np.int32)
    strengths=np.empty(len(z),dtype=np.float32)
    if second:
        alt=np.empty_like(ids)
        ast=np.empty_like(strengths)
    for j in range(0,len(z),4096):
        sl=slice(j,j+4096)
        dots=z[sl]@bank.T
        r=np.arange(len(dots))
        ids[sl]=dots.argmax(1)
        strengths[sl]=dots[r,ids[sl]]
        if second:
            dots[r,ids[sl]]=-np.inf
            alt[sl]=dots.argmax(1)
            ast[sl]=dots[r,alt[sl]]
    if second:return ids,strengths,alt,ast
    return ids,strengths

def top_means(z,photo,ids,scores,n,default):
    # Retain the strongest match from each distinct training photo, then truncate.
    order=np.lexsort((-scores,ids))
    cuts=np.r_[0,np.cumsum(np.bincount(ids,minlength=len(default)))]
    means=default.copy()
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        block=order[a:b]
        if len(block)==0:continue
        first=np.unique(photo[block],return_index=True)[1]
        selected=block[np.sort(first)[:n]]
        means[j]=z[selected].mean(0)
    return means

def learn(raw,photo,k=K):
    rng=np.random.default_rng(51931)
    # The floor and fractional exponent prevent small-variance noise from dominating.
    idx=rng.choice(len(raw),min(49152,len(raw)),replace=False)
    x=raw[idx]
    mu=x.mean(0,dtype='d').astype('f')
    x-=mu
    eig,rot=np.linalg.eigh((x.T@x)/len(x))
    top=np.argsort(-eig)[:RANK]
    proj=rot[:,top]*(np.maximum(eig[top],0)+.025*eig.max()+1e-7)**(-.22)
    state={'mean':mu,'proj':proj}
    z=np.empty((len(raw),RANK),dtype='f')
    for j in range(0,len(raw),8192):
        z[j:j+8192]=transform(state,raw[j:j+8192])
    x=z[idx]
    bank=x[:k].copy()
    for _ in range(9):
        ids,score=best(x,bank)
        order=np.argsort(ids)
        classes,starts=np.unique(ids[order],return_index=True)
        bank[classes]=unit(np.add.reduceat(x[order],starts,axis=0))
    log('spherical clusters',float(score.mean()))
    for n in (176,96):
        ids,score,alt,ast=best(z,bank,True)
        pos=top_means(z,photo,ids,score+.2*(score-ast),n,bank)
        neg=top_means(z,photo,alt,ast,n,np.zeros_like(bank))
        bank=unit(.80*pos+.1*bank-.10*neg)
        log('refinement',n,'median cluster size',np.median(np.bincount(ids)))
    state['bank']=bank
    return state,best(z,bank)

def fit(imgs,photo):
    return learn(extract(imgs),photo)[0]

def assign(state,imgs):
    ids=np.empty(len(imgs),dtype=np.int32)
    scores=np.empty(len(imgs),dtype=np.float32)
    for j in range(0,len(imgs),BATCH):
        sl=slice(j,j+BATCH)
        ids[sl],scores[sl]=best(transform(state,features(imgs[sl])),state['bank'])
    return ids,scores

def load():
    with np.load(ROOT/'weights.npz',allow_pickle=False) as f:return dict(f)

def cache(split,ids,scores):
    tmp=ROOT/(split+'.tmp.npz')
    np.savez(tmp,ids=ids,scores=scores)
    tmp.replace(ROOT/(split+'.npz'))
    log(split,len(ids),'cached')

def main():
    from round5.shared import data
    parser=argparse.ArgumentParser()
    parser.add_argument('--fit',action='store_true')
    parser.add_argument('--predict',nargs='*',default=[])
    args=parser.parse_args()
    if args.fit:
        imgs,boxes=data('train')
        raw=extract(imgs)
        assert len(raw)==len(boxes)
        photo=boxes[:,0].copy()
        del imgs,boxes
        state,(ids,scores)=learn(raw,photo)
        np.savez(ROOT/'weights.npz',**state)
        cache('train',ids,scores)
        del raw
    if args.predict:
        state=load()
        for split in args.predict:
            imgs,_=data(split)
            cache(split,*assign(state,imgs))
            del imgs

if __name__=='__main__':main()
