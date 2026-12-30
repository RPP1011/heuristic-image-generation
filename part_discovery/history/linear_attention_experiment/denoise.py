"""Class-conditional synthesis from Gaussian noise in pixel space, using closed-form fitting."""
import numpy as np
from visual import encode,attend
from scipy.ndimage import gaussian_filter
from scipy.linalg import solve
from pathlib import Path
import sys,time
SIGMAS=[.26,.14,.075,.038]
MODES=['local','uniform','attention']
def tiles(a):
    return a.reshape(len(a),12,3,12,3,-1).transpose(0,1,3,2,4,5).reshape(len(a),144,-1)
def frame(a):
    return a.reshape(-1,12,12,3,3,3).transpose(0,1,3,2,4,5).reshape(-1,36,36,3)
def low(x,s):
    return gaussian_filter(x,(0,s,s,0),mode='reflect')
def prior(x,y):
    # Class-conditioned full-image low rank Gaussian. Sample it directly
    # at the first finite noise level instead of learning the high-noise steps.
    m=[];basis=[]
    for c in np.unique(y):
        a=x[y==c].reshape((y==c).sum(),-1)
        avg=a.mean(0);m.append(avg)
        u,s,vt=np.linalg.svd(a-avg,full_matrices=False)
        basis.append(vt[:24]*s[:24,None]/np.sqrt(len(a)-1))
    return np.array(m),np.array(basis,dtype='f')
def initial(model,y,seed):
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((len(y),24),dtype='f')
    a=np.empty((len(y),3888),'f')
    for i in np.unique(y):
        a[y==i]=model['mean'][i]+z[y==i]@model['basis'][i]
    return a.reshape(-1,36,36,3)+SIGMAS[0]*rng.standard_normal((len(y),36,36,3),dtype='f')

def descriptors(x,sigma,mode=None):
    guide=low(x,.55+sigma*3.8)
    h,p=encode(guide.clip(0,1))
    smooth=tiles(guide);m=smooth.reshape(len(x),144,9,3).mean(2)
    raw=tiles(x)
    dc=np.tile(m,(1,1,9))
    texture=(raw-dc)/sigma
    smooth_delta=(smooth-dc)/sigma
    broad=tiles(low(guide,2.2)).reshape(len(x),144,9,3).mean(2)
    coarse=(m-broad)/sigma
    # Same 120D near/color/surround vector for every method. Include fixed
    # interaction terms so a linear solve can condition on local structure.
    p=np.sqrt(p)
    detail=texture.reshape(len(x),144,9,3).mean(-1)
    guide_luma=smooth_delta.reshape(len(x),144,9,3).mean(-1)
    energy=np.sqrt(np.mean(guide_luma**2,axis=-1,keepdims=True)+.01)
    level=(m-.5)*3
    val=np.concatenate([level,coarse,energy,guide_luma,detail],2)
    local=np.concatenate([np.ones_like(energy),h,texture,smooth_delta,coarse,energy,
                  texture/(1+energy),smooth_delta/(1+energy),h[:,:,:12]*energy,
                  level**2,texture*np.tile(level,(1,1,9)),smooth_delta*np.tile(level,(1,1,9))],2)
    # Local and uniform controls have no learned attention weights.
    blocks=[local]
    for variant in ['uniform','attention']:
        if mode=='local' or (mode is not None and variant!=mode):continue
        avg=np.broadcast_to(val.mean(1,keepdims=True),val.shape) if variant=='uniform' else attend(p,val)
        dist=val-avg
        blocks.append(np.concatenate([avg,dist**2,dist[:,:,:3].repeat(9,axis=2)*texture,
                                   avg[:,:,6:7]*texture,avg[:,:,6:7]*smooth_delta],axis=-1))
    return [a.reshape(len(x)*144,-1) for a in blocks]

def train(x,y,folder,seed=303):
    folder=Path(folder);folder.mkdir(exist_ok=True)
    mean,basis=prior(x,y)
    np.savez_compressed(folder/'start.npz',mean=mean,basis=basis)
    rng=np.random.default_rng(seed)
    for step,s in enumerate(SIGMAS):
        G=None;t=time.time()
        for ii in range(0,len(x),24):
            clean=x[ii:ii+24]
            noise=rng.standard_normal(clean.shape,dtype='f')
            noisy=clean+s*noise
            blocks=descriptors(noisy,s)
            X=np.concatenate(blocks,axis=1)
            Y=tiles(-noise).reshape(-1,27)
            if G is None:
                G=np.zeros((X.shape[1],)*2,'d');rhs=np.zeros((X.shape[1],27),'d')
            G+=X.T@X;rhs+=X.T@Y
        idx=np.split(np.arange(len(G)),np.cumsum([v.shape[1] for v in blocks])[:-1])
        arrays={}
        for i,mode in enumerate(MODES):
            sel=idx[0] if i==0 else np.r_[idx[0],idx[i]]
            gram=G[np.ix_(sel,sel)]
            penalty=.001*np.maximum(gram.diagonal(),G[0,0]*1e-3)
            w=solve(gram+np.diag(penalty),rhs[sel],assume_a='pos')
            arrays[mode]=w.astype('f')
        np.savez(folder/f'step{step}.npz',**arrays)
        print('trained',folder,s,round(time.time()-t,2),flush=True)
def load(folder):
    m=dict(np.load(Path(folder)/'start.npz'))
    m['steps']=[dict(np.load(Path(folder)/f'step{i}.npz')) for i in range(len(SIGMAS))]
    return m
def predict(x,model,step,mode):
    s=SIGMAS[step]
    X=np.concatenate(descriptors(x,s,mode),axis=1)
    return x+s*frame(X@model['steps'][step][mode])
def generate(model,y,seed,mode):
    x=initial(model,y,seed)
    return sample(model,x,mode)
def sample(model,x,mode):
    for i,s in enumerate(SIGMAS):
        out=[]
        for start in range(0,len(x),24):
            a=x[start:start+24]
            clean=predict(a,model,i,mode)
            out.append(clean+(a-clean)*((SIGMAS+[0])[i+1]/s))
        x=np.concatenate(out)
    return x.clip(0,1)
if __name__=='__main__':
    name=sys.argv[1];data=np.load(name+'.npz');ix=~data['test']
    train(data['x'][ix].astype('f')/255,data['y'][ix],name)
