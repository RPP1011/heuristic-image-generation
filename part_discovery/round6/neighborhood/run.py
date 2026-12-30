"""Discover photographic contexts around a frozen anonymous anchor and fit joint shape/appearance priors."""
from pathlib import Path
import json
import numpy as np
import cv2
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
K,N,H,RANK,SEED=6,20,128,5,6104
A=104
Y,X=np.mgrid[0:H,0:H].astype('f')
XY=np.stack([X,Y],-1)
OUTER=(np.maximum(abs(X-63.5),abs(Y-63.5))>16)

def source():
    b=np.load('round5/work/train_boxes.npy')
    d=np.load('round5/context/train.npz')
    manifest=json.loads(Path('round5/manifest.json').read_text())['train']
    rows=np.where((d['ids']==A)&(d['scores']>=.68))[0]
    keep=[];imgs=[]
    for i in np.unique(b[rows,0]):
        p=Path('photos')/(str(manifest[i])+'.jpg')
        if not p.is_file():raise FileNotFoundError(p)
        g=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
        h,w=g.shape
        for j in rows[b[rows,0]==i]:
            _,x,y,s=b[j]
            r=int(2*s)
            if min(x,y,w-x,h-y)<r:continue
            im=g[y-r:y+r,x-r:x+r]
            imgs.append(cv2.resize(im,(H,H),interpolation=cv2.INTER_AREA if H<=2*r else cv2.INTER_CUBIC))
            keep.append(j)
    rows=np.array(keep)
    return np.stack(imgs),rows,b[rows,0],d['scores'][rows]

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def context(img):
    # Remove anchor pixels before any processing. Use texture, contrast and signed
    # brightness at multiple resolutions, preserving layout in the outer cells.
    a=img.astype('f')
    a-=a[OUTER].mean()
    a[~OUTER]=0
    a/=a[OUTER].std()+8
    def cells(arr,n):
        return cv2.resize(arr,(n,n),interpolation=cv2.INTER_AREA)
    def grid(z,n):
        y=cells(z,n)
        y[n*3//8:n*5//8,n*3//8:n*5//8]=0
        return unit(y.ravel())
    b=cv2.GaussianBlur(a,(0,0),1.2)
    dx=cv2.Sobel(b,cv2.CV_32F,1,0)
    dy=cv2.Sobel(b,cv2.CV_32F,0,1)
    ori=np.stack([np.abs(dx),np.abs(dy),np.abs(dx+dy)*.707,np.abs(dx-dy)*.707],-1)
    ori[~OUTER]=0
    e=cells(ori,16)
    orient=e/(e.sum(-1,keepdims=True)+.35)
    orient-=orient.mean(axis=(0,1),keepdims=True)
    orient[6:10,6:10]=0
    det=np.log(.05+e.sum(-1))
    det-=det.mean()
    det[6:10,6:10]=0
    band=b-cv2.GaussianBlur(b,(0,0),9)
    return unit(np.r_[.8*grid(a,8),.80*grid(a,16),.85*grid(band,16),.65*unit(det.ravel()),.85*unit(orient.ravel())])

def diverse(scores,photos,n):
    order=np.argsort(-scores,kind='stable')
    unique=np.unique(photos[order],return_index=True)[1]
    return order[np.sort(unique)[:n]]
def discover(F,photos,quality):
    bonus=.4*(quality-.68)
    sim=F@F.T
    same=photos[:,None]==photos[None]
    votes=np.stack([diverse(np.where(same[i],-10,sim[i]+bonus),photos,N) for i in range(len(F))])
    assert not (photos[votes]==photos[:,None]).any()
    consensus=F[votes].mean(1)
    heads=unit(.20*F+.8*consensus)
    merit=(F*consensus).sum(1)+bonus
    # Rank recurrent layouts, discounting those close to existing modes.
    priority=merit.copy();picks=[]
    for _ in range(K):
        j=priority.argmax()
        picks.append(j)
        novelty=1-np.maximum(heads@heads[j],0)
        priority=np.minimum(priority,merit*novelty)
        priority[j]=-100
    centers=heads[picks]
    for it in range(8):
        scores=F@centers.T
        ids=scores.argmax(1)
        groups=[]
        for k in range(K):
            take=np.where(ids==k)[0]
            rank=diverse(scores[take,k]+bonus[take],photos[take],N)
            members=take[rank]
            assert len(members)>=12,(it,k,len(members))
            groups.append(members)
        centers=unit(np.stack([F[g].mean(0) for g in groups]))
    return groups,centers

def warp(a,f):
    return cv2.remap(a,XY+f,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)

def align(z):
    # Canonical-to-observation displacement. Re-estimate against the consensus.
    base=z.mean(0)
    for _ in range(2):
        flow=[];aligned=[]
        for obs in z:
            d=cv2.calcOpticalFlowFarneback(
                128+45*base,128+45*obs,None,.5,3,29,4,7,1.5,0)
            d=cv2.GaussianBlur(d,(0,0),6)
            d*=np.minimum(1,7/(np.linalg.norm(d,axis=2,keepdims=True)+1e-6))
            flow.append(d)
            aligned.append(warp(obs,d))
        base=np.mean(aligned,axis=0)
    return np.stack(aligned),np.stack(flow)

def fit_mode(images):
    a=images.astype('f')
    mu=a.mean((1,2));sigma=np.sqrt(a.var((1,2))+36)
    z=(a-mu[:,None,None])/sigma[:,None,None]
    aligned,flow=align(z)
    # Joint PCA. Register photometric variation and deformation together.
    v=np.column_stack([aligned.reshape(len(a),-1),flow.reshape(len(a),-1)/6,
                       (mu-128)*.70,(np.log(sigma)-4)*70])
    m=v.mean(0)
    delta=v-m
    _,ev=np.linalg.eigh(delta@delta.T)
    loadings=ev[:,-RANK:][:,::-1].T@delta/np.sqrt(len(a)-1)
    return m,loadings.astype("f"),float(np.square(loadings).sum()*(len(a)-1)/np.square(delta).sum())

def render(v):
    appearance=v[:H*H].reshape(H,H)
    flow=v[H*H:-2].reshape(H,H,2)*6
    inverse=-flow
    for _ in range(3):inverse=-warp(flow,inverse)
    lum=128+v[-2]/.7
    contrast=np.exp(4+v[-1]/70)
    return np.rint(warp(appearance,inverse)*contrast+lum).clip(0,255).astype('uint8')
def sample(state,n=16,seed=SEED):
    rng=np.random.default_rng(seed)
    latents=.75*rng.standard_normal((len(state['mean']),n,RANK)).clip(-2,2).astype('f')
    v=state['mean'][:,None]+latents@state['basis']
    return np.stack([np.stack([render(r) for r in u]) for u in v])
def load():
    with np.load(ROOT/'weights.npz') as f:return dict(f)

def main():
    imgs,rows,photos,quality=source()
    print('eligible',len(rows),'distinct photos',len(np.unique(photos)),flush=True)
    f=np.stack([context(a) for a in imgs])
    groups,centers=discover(f,photos,quality)
    members=np.full((K,N),-1,'i')
    details=[]
    weights=[]
    for i,g in enumerate(groups):
        members[i,:len(g)]=rows[g]
        mu,b,var=fit_mode(imgs[g])
        weights.append((mu,b))
        sim=f[g]@f[g].T
        pair=np.mean(sim[~np.eye(len(g),dtype=bool)])
        details.append(dict(k=i,n=len(g),mean_anchor=float(quality[g].mean()),pair_context=float(pair),explained=var))
        print(details[-1],flush=True)
    mean,basis=map(np.stack,zip(*weights))
    np.savez_compressed(ROOT/'weights.npz',mean=mean,basis=basis,centers=centers)
    state=load()
    images=sample(state)
    np.savez_compressed(ROOT/'samples.npz',images=images,members=members)
    stats=dict(eligible=len(rows),photos=len(np.unique(photos)),groups=details,
               cosine=(centers@centers.T).tolist())
    (ROOT/'stats.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
