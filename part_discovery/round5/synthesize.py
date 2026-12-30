"""Shared, label-free generative fit and sampler for anonymous patch clusters."""
from round5.shared import root,data
import cv2,numpy as np,sys,hashlib,json
from scipy.fft import dctn,idctn
arms=['context','graph','hierarchy','repeat']
def distinct(ids,scores,photos,n):
    out={}
    for j in np.argsort(-scores,kind='stable'):
        k=int(ids[j])
        if k<0:continue
        p=out.setdefault(k,{})
        if len(p)<n:p.setdefault(int(photos[j]),int(j))
    return {k:np.array(list(v.values()),dtype=int) for k,v in sorted(out.items())}
def standard(v):
    x=v.astype('f')
    return (x-x.mean((-2,-1),keepdims=True))/np.maximum(x.std((-2,-1),keepdims=True),12.)
def warp(a,t):
    best=-np.inf
    for side in (40,36,44):
        z=cv2.resize(a,(side,side),interpolation=cv2.INTER_LINEAR)
        pad=5+(40-side)//2
        z=cv2.copyMakeBorder(z,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
        corr=cv2.matchTemplate(z[4:-4,4:-4],t[4:-4,4:-4],cv2.TM_CCOEFF_NORMED)
        assert corr.shape==(11,11)
        penalty=np.square(np.arange(-5,6))*.003
        c=corr-penalty[:,None]-penalty[None,:]-.006*abs(side-40)
        r,q=divmod(int(c.argmax()),11)
        if c[r,q]>best:
            best=c[r,q];pic=z[r:r+40,q:q+40];tr=(side,r-5,q-5)
    return pic,tr
def align(a):
    ref=standard(a).mean(0)
    for _ in range(2):
        v,tr=zip(*(warp(img,ref) for img in a))
        z=standard(np.stack(v))
        ref=z.mean(0)
    return z,np.array(tr,dtype='i')
def dctfit(a):
    v=dctn(a,axes=(1,2),norm='ortho')[:,:24,:24].reshape(len(a),-1)
    mean=v.mean(0)
    x=v-mean
    _,u=np.linalg.eigh((x@x.T).astype('d'))
    # Rows of the factor map incorporate the sample standard deviations.
    axes=(u[:,-6:][:,::-1].T@x)/np.sqrt(len(a)-1)
    return np.vstack((mean,axes)).astype('f')
def sample(w,n,seed,scale=.65):
    rng=np.random.default_rng(seed)
    v=w[0]+scale*rng.normal(size=(n,6))@w[1:]
    a=idctn(v.reshape(n,24,24),s=(40,40),axes=(1,2),norm='ortho')
    return np.clip(np.rint(126+54*a),0,255).astype('uint8')
def sample_seed(k):return 82490+int(k)
def fit(name):
    a,boxes=data('train')
    dst=root/name
    pred=np.load(dst/'train.npz')
    ids,scores=pred['ids'],pred['scores']
    assert ids.shape==scores.shape==(len(a),) and np.isfinite(scores).all()
    groups=distinct(ids,scores,boxes[:,0],32)
    keys=[];weights=[];indices=[];transform=[];allgen=[]
    for k,j in groups.items():
        if len(j)<20:continue
        z,t=align(a[j].astype('f'))
        w=dctfit(z)
        keys.append(k);weights.append(w);indices.append(np.pad(j,(0,32-len(j)),constant_values=-1))
        transform.append(np.pad(t,[(0,32-len(j)),(0,0)],constant_values=-1))
        allgen.append(sample(w,16,sample_seed(k)))
    np.savez_compressed(dst/'prior.npz',keys=keys,weights=weights)
    np.savez_compressed(dst/'members.npz',indices=indices,transform=transform)
    np.savez_compressed(dst/'draws.npz',keys=keys,imgs=allgen)
    print(name,len(keys),len(groups),len(keys)*16,hashlib.sha256((dst/'draws.npz').read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:] or arms:fit(k)
