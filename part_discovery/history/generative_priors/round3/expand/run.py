"""Two tests of a signed spatial-frequency feature expansion. Run from relations/."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='1'
import sys,time,json
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from encode_cpu import scale
from prequant import prequant
from reconstruct import metrics, target as clean_photo, frame, tile
from dataset import load

ROOT=Path(__file__).resolve().parent
NAMES=('baseline71','magnitude','luma','primary','budget71')
START=time.monotonic()
def log(*a):print(round(time.monotonic()-START,2),*a,flush=True)
def byte(x):return x.round().clip(0,255).astype('uint8')

def basis():
    # Orthogonal 12x12 DCT-II basis, ordered by the sum of spatial orders.
    wave=np.cos(np.pi*np.outer(np.arange(8),np.arange(12)+.5)/12)
    wave/=np.linalg.norm(wave,axis=1,keepdims=True)
    return np.stack([np.outer(wave[i],wave[s-i]).ravel() for s in range(1,8) for i in range(s+1)],1).astype('f')
B=basis()
assert B.shape==(144,35) and np.allclose(B.T@B,np.eye(35),atol=2e-6)
MIX=np.array([[1/3,1,-.5],[1/3,-1,-.5],[1/3,0,1]],'f')
def expand(rgb,iy,ix):
    # Input is a masked source in prediction, never the target frame. A 3-px grid
    # step and 12-px support match the original patch measurements.
    a=scale(rgb.astype('f',copy=False),168)@MIX
    patch=np.lib.stride_tricks.sliding_window_view(a,(12,12),axis=(0,1))[::3,::3]
    p=patch[iy,ix].reshape(-1,3,144)
    z=np.column_stack([p[:,0]@B,p[:,1]@B[:,:9],p[:,2]@B[:,:9]])/96.
    return z.reshape(iy.shape+(53,))
def transform(x,name):
    if name=='primary':return x
    if name=='baseline71':return x[...,:71]
    if name=='luma':return x[...,:106]
    if name=='budget71':return x[...,53:]
    if name=='magnitude':
        a=x.copy();np.abs(a[...,71:],out=a[...,71:]);return a
    raise ValueError(name)
def ridge(X,y,lam):
    # Local centered ridge. Same penalty rule across arms.
    m=X.mean(0,dtype='d');b=y.mean(0,dtype='d')
    X=(X-m.astype('f'))
    yy=(y-b.astype('f'))
    G=X.T@X
    G.flat[::len(G)+1]+=lam*np.trace(G)/len(G)
    w=np.linalg.solve(G.astype('d'),(X.T@yy).astype('d')).astype('f')
    return w,(b-m@w).astype('f')
def full_sites(src,z,idx):
    y,x=np.divmod(idx,56)
    a=(y[:,None]-2+np.arange(2)).clip(0,52)
    b=(x[:,None]-2+np.arange(2)).clip(0,52)
    iy,ix=np.broadcast_arrays(a[:,:,None],b[:,None,:])
    xy=np.unique(iy*53+ix,return_inverse=True)
    pos,inv=xy
    added=expand(src,*np.divmod(pos,53))[inv.ravel()].reshape(iy.shape+(53,))
    return np.concatenate([z[iy,ix],added],3).reshape(len(idx),4,124)
def photo(i):
    a=cv2.imread(f'photos/{i}.jpg',cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.resize(a,(192,192),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')
def fit_full():
    ids=load('groups')['discover'];assert len(ids)==320
    rng=np.random.default_rng(328)
    X=np.empty((len(ids)*384,4,124),'f')
    Y=np.empty((len(X),27),'f')
    for j,i in enumerate(ids):
        a=photo(i);z=prequant(a,168)
        ix=rng.choice(3136,384,replace=False)
        X[j*384:j*384+384]=full_sites(a,z,ix)
        Y[j*384:j*384+384]=tile(clean_photo(i))[ix]
        if (j+1)%80==0:log('full training images',j+1)
    bank={}
    for key in NAMES:
        bank[key+'_W'],bank[key+'_b']=ridge(transform(X,key).reshape(len(X),-1),Y,.001)
        log('full fit',key)
    np.savez(ROOT/'full_weights.npz',**bank)
    return bank
def decode(src,z,bank):
    x=full_sites(src,z,np.arange(3136))
    return {key:byte(frame(transform(x,key).reshape(len(x),-1)@bank[key+'_W']+bank[key+'_b'])) for key in NAMES}
def assess(images,target,name):
    per={key:np.array([metrics(a,b) for a,b in zip(frames,target)]) for key,frames in images.items()}
    report={}
    for key,a in per.items():
        delta=a-per['baseline71']
        report[key]={'mean':a.mean(0).tolist(),'delta':delta.mean(0).tolist(),
            'paired_half95':(1.96*delta.std(0,ddof=1)/np.sqrt(len(a))).tolist(),
            'psnr_wins':int((delta[:,0]>0).sum()),'per_case':a.tolist()}
        log(name,key,report[key]['mean'])
    (ROOT/(name+'_metrics.json')).write_text(json.dumps(dict(columns=['rgb_psnr','luma_ssim','luma_mae'],results=report),indent=1))
def full():
    weights=fit_full()
    ids=load('groups')['validate'];assert len(ids)==80
    assert not set(ids)&set(load('groups')['discover'])
    images={key:[] for key in NAMES}
    for i in ids:
        a=photo(i);z=prequant(a,168)
        for key,v in decode(a,z,weights).items():images[key].append(v)
    np.savez(ROOT/'full_images.npz',ids=ids,**images)
    assess(images,[clean_photo(i) for i in ids],'full')

# Masked strip prediction. All orientation-specific output strips run from the
# adjacent side inward. Tangent coordinates go left to right or top to bottom.
def coordinates(y,x):
    assert y%3==x%3==0 and 36<=y<=96 and 36<=x<=96
    t=np.arange(12)[:,None,None]+np.array([-2,-1])[None,None,:]
    n=np.array([0,2])[None,:,None]
    i,j=y//3,x//3
    pairs=[(i-5-n,j+t),(i+13+n,j+t),(i+t,j-5-n),(i+t,j+13+n)]
    iy,ix=np.stack([np.broadcast_arrays(a,b) for a,b in pairs],axis=1)
    assert min(iy.min(),ix.min())>=0 and max(iy.max(),ix.max())<=52
    return iy,ix

def shell(case,y,x):
    iy,ix=coordinates(y,x)
    assert case['valid'][iy,ix].all(), 'invalid context'
    return np.concatenate([case['z'][iy,ix],expand(case['rgb'],iy,ix)],axis=-1)

def sides(x,name):
    # A pair of adjacent centers, pointing at the same three-pixel tangent strip.
    # Average only after signed/magnitude transformation.
    a=transform(x,name).mean(-2)
    return np.concatenate([a,a[:,[1,0,3,2]]],axis=-2)

def to_strips(t):
    # Four predictions per pixel, indexed by originating side.
    a=np.stack([t,t[::-1],t.transpose(1,0,2),t[:,::-1].transpose(1,0,2)])
    return a.reshape(4,36,12,3,3).transpose(0,2,1,3,4).reshape(4,12,324)

def unstrip(a):
    s=a.reshape(4,12,36,3,3).transpose(0,2,1,3,4).reshape(4,36,36,3)
    return np.stack([s[0],s[1,::-1],s[2].transpose(1,0,2),s[3,::-1].transpose(1,0,2)])

def blend(s):
    a,b=np.mgrid[:36,:36].astype('f')
    w=(np.stack([a,35-a,b,35-b])+4.)**-2
    return byte((w[...,None]*s).sum(0)/w.sum(0)[...,None])

def fit_masked():
    from round3.shared import cases,load_case,target
    train=cases('discover')
    assert len(train)==1280 and len(set(i for i,y,x in train))==320
    assert np.array_equal(unstrip(to_strips(np.arange(36*36*3).reshape(36,36,3))),np.tile(np.arange(36*36*3).reshape(1,36,36,3),(4,1,1,1)))
    X=np.empty((len(train),4,12,2,2,124),'f')
    Y=np.empty((len(train),4,12,324),'f')
    for j,(i,y,x) in enumerate(train):
        case=load_case(i,y,x)
        X[j]=shell(case,y,x)
        Y[j]=to_strips(target(i)[y:y+36,x:x+36])
        if (j+1)%160==0:log('contexts',j+1)
    bank={}
    for key in NAMES:
        a=sides(X,key)
        for side in range(4):
            u=a[:,side].reshape(len(a)*12,-1)
            v=Y[:,side].reshape(len(a)*12,-1)
            sw,sb=ridge(u,v,.35)
            bank[key+str(side)+'_W']=sw
            bank[key+str(side)+'_b']=sb
        del a
        log('mask fit',key)
    np.savez(ROOT/'mask_weights.npz',**bank)
    return bank

@lru_cache(maxsize=1)
def weights():
    with np.load(ROOT/'mask_weights.npz') as d:return dict(d)

def strip_predict(context,key,bank):
    a=sides(context[None],key)[0]
    strips=np.stack([a[h].reshape(12,-1)@bank[key+str(h)+'_W']+bank[key+str(h)+'_b'] for h in range(4)])
    return blend(unstrip(strips))

def predict(case,y,x):
    """Decode a missing 36x36 RGB patch using visible sites and the primary weights."""
    return strip_predict(shell(case,y,x),'primary',weights())

def masked():
    from round3.shared import cases,load_case,target
    test=cases('validate')
    assert len(test)==80 and not set(i for i,y,x in test)&set(load('groups')['discover'])
    bank=fit_masked()
    out={k:[] for k in NAMES}
    for i,y,x in test:
        context=shell(load_case(i,y,x),y,x)
        for k in NAMES:out[k].append(strip_predict(context,k,bank))
    np.savez_compressed(ROOT/'predictions.npz',cases=np.array(test,dtype='i'),**out)
    assess(out,[target(i)[y:y+36,x:x+36] for i,y,x in test],'masked')

if __name__=='__main__':
    if '--masked-only' not in sys.argv:full()
    if '--full-only' not in sys.argv:masked()
