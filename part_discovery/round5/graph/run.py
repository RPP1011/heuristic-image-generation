"""Cross-photo anchor graph miner on signed local contrast and fine-scale texture."""
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from round5.shared import data
import json,time

ROOT=Path(__file__).resolve().parent
K=448
SEED=50819
BATCH=1024
T=time.monotonic()
def log(*a):print(round(time.monotonic()-T,1),*a,flush=True)
def blocks(n,size=BATCH):
    for i in range(0,n,size):yield slice(i,min(i+size,n))
def unit(x):
    return x/np.maximum(np.sqrt((x*x).sum(1,keepdims=True)),1e-7)
def descriptors(imgs):
    # Non-overlapping 4x4 cells. Preserve polarity and spatial order.
    a=imgs.astype('f').reshape(-1,10,4,10,4).transpose(0,1,3,2,4)
    m=a.mean((3,4))
    rms=np.sqrt(((a-m[...,None,None])**2).mean((3,4))+4)
    def avg(t):return uniform_filter(t,(1,5,5),mode='reflect')
    mu=avg(m)
    sig=np.sqrt(np.maximum(avg(m*m)-mu*mu,0)+64)
    low=np.tanh((m-m.mean((1,2),keepdims=True))/(m.std((1,2),keepdims=True)+8))
    band=np.tanh((m-mu)/sig)
    edge=np.log(rms)
    edge-=edge.mean((1,2),keepdims=True)
    def f(x):return unit(x.reshape(len(x),100))
    return unit(np.hstack([.60*f(low),f(band),.73*f(edge)]))
def features(imgs):
    z=np.empty((len(imgs),300),'f')
    for i in blocks(len(z)):z[i]=descriptors(imgs[i])
    return z
def distinct(index,quality,photos,n):
    # One strongest representative per source image.
    order=index[np.argsort(-quality,kind='stable')]
    keep=np.unique(photos[order],return_index=True)[1]
    return order[np.sort(keep)[:n]]
def mine(z,photos):
    rng=np.random.default_rng(SEED)
    order=rng.permutation(len(z))
    na=min(12288,len(order)//5)
    anchors=order[:na]
    pool=order[na:na+65536]
    ref=z[pool]
    heads=np.empty((na,300),'f')
    coh=np.empty(na,'f')
    supports=np.empty((na,32),'i')
    for j,i in enumerate(blocks(na,160)):
        a=anchors[i]
        scores=z[a]@ref.T
        scores[photos[a,None]==photos[pool][None,:]]=-2
        subset=np.argpartition(scores,-96,axis=1)[:,-96:].copy()
        for r,s in enumerate(subset):
            p=distinct(pool[s],scores[r,s],photos,32)
            assert len(p)==32 and not np.any(photos[p]==photos[a[r]])
            supports[i.start+r]=p
        votes=z[supports[i]]
        center=votes.mean(1)
        coh[i]=(center*z[a]).sum(1)
        heads[i]=unit(.20*z[a]+.80*center)
        if j%20==0:log('graph anchors',i.stop)
    del scores,ref
    # Salience combines cross-photo agreement with detail that survives averaging.
    # Geometric mean of horizontal and vertical variation discourages plain ramps.
    arr=heads[:,100:200].reshape(-1,10,10)
    dx=np.square(np.diff(arr,axis=2)).sum((1,2))
    dy=np.square(np.diff(arr,axis=1)).sum((1,2))
    detail=np.sqrt(dx*dy)
    quality=coh*np.power(.12+detail,.45)
    # Greedy diversity penalty suppresses redundant modes without a shape template.
    avail=quality.copy()
    picks=[]
    for j in range(K):
        b=avail.argmax()
        picks.append(b)
        match=np.maximum(heads@heads[b],0)
        avail=np.minimum(avail,quality*np.maximum(1-match,0)**.80)
        avail[b]=-1
    sel=np.array(picks)
    return heads[sel],dict(anchors=anchors[sel],neighbors=supports[sel],consensus=coh[sel],detail=detail[sel])
def classify(centers,z):
    sim=z@centers.T
    j=sim.argmax(1).astype('i')
    return j,sim[np.arange(len(j)),j]
def classify_all(centers,z):
    ids=np.empty(len(z),'i')
    scores=np.empty(len(z),'f')
    for i in blocks(len(z)):ids[i],scores[i]=classify(centers,z[i])
    return ids,scores

def refine(centers,z,photos):
    # Adjust using only high-scoring assigned windows, retaining seed evidence.
    ids,scores=classify_all(centers,z)
    groups=np.argsort(ids,kind='stable')
    groups=np.split(groups,np.cumsum(np.bincount(ids,minlength=K))[:-1])
    new=centers.copy()
    for j,ind in enumerate(groups):
        p=distinct(ind,scores[ind],photos,48)
        if len(p)>=12:new[j]=.34*centers[j]+.66*z[p].mean(0)
    return unit(new)

def fit(imgs,boxes):
    z=features(imgs)
    log('train descriptors',z.shape)
    photos=boxes[:,0]
    centers,proof=mine(z,photos)
    np.savez_compressed(ROOT/'support.npz',**proof)
    log('mined',centers.shape)
    for _ in range(2):centers=refine(centers,z,photos)
    return dict(centers=centers)
def load():
    with np.load(ROOT/'weights.npz') as f:return dict(f)
def assign(state,imgs):
    ids=np.empty(len(imgs),'i')
    scores=np.empty(len(imgs),'f')
    for i in blocks(len(imgs)):
        ids[i],scores[i]=classify(state['centers'],descriptors(imgs[i]))
    return ids,scores

def main():
    state=fit(*data('train'))
    np.savez(ROOT/'weights.npz',**state)
    log('weights frozen')
    state=load()
    stats={}
    for split in ['train','name','cars','bikes']:
        imgs,boxes=data(split)
        ids,scores=assign(state,imgs)
        np.savez(ROOT/(split+'.npz'),ids=ids,scores=scores)
        log('assigned',split,len(ids))
        if split=='train':
            n=np.bincount(ids,minlength=K)
            distinct_photo=np.bincount(np.unique(boxes[:,0].astype('int64')*K+ids)%K,minlength=K)
            stats['count']=n.tolist()
            stats['distinct_photos']=distinct_photo.tolist()
            stats['scores_percentiles']=np.percentile(scores,[5,25,50,75,95]).tolist()
            (ROOT/'train_stats.json').write_text(json.dumps(stats,indent=2))
        del imgs,boxes
if __name__=='__main__':main()
