"""Recover RGB from unpooled, discrete ImageNet word grids with a sparse linear solve."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,time,cv2,numpy as np
from scipy import sparse
from dataset import load
cv2.setNumThreads(1)
root=Path('round2/inverse')
sizes={'L0':992,'L1':2000,'L2':512}
V=dict(np.load('vocabulary.npz'))
C=V['c2'].astype('f').T.copy()
start=time.time()
def log(*args):print(round(time.time()-start,1),*args,flush=True)
def code(i):
    with np.load('cache/'+str(i)+'.npz') as d:
        a=d['a168'];b=d['b168']
    p=np.lib.stride_tricks.sliding_window_view(b,(9,9))[...,::4,::4]
    z=(V['w1'][p].reshape(-1,288)/3).astype('e').astype('f')
    c=(z@C).astype('e').astype('f').argmax(1).astype('int16').reshape(41,41)
    return {'L0':a,'L1':b,'L2':c}
def target(i):
    a=cv2.imread('photos/'+str(i)+'.jpg',cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    a=cv2.resize(a,(192,192),interpolation=cv2.INTER_AREA)
    return cv2.resize(a,(168,168),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
def tile(a):
    return a.reshape(56,3,56,3,3).transpose(0,2,1,3,4).reshape(3136,27)
def frame(a):
    return a.reshape(56,56,3,3,3).transpose(0,2,1,3,4).reshape(168,168,3)
def design(grids,names,idx):
    # All terms for an output tile depend only on its aligned 4x4 local window of IDs.
    y,x=idx//56,idx%56
    parts=[];offset=0
    for name in names:
        grid=grids[name];n=len(grid);k=sizes[name]
        c=(56-n-3)//2
        u=(y[:,None]-c-3+np.arange(4)).clip(0,n-1)
        v=(x[:,None]-c-3+np.arange(4)).clip(0,n-1)
        words=grid[u[:,:,None],v[:,None,:]].reshape(-1,16)
        parts.append(offset+np.arange(16,dtype='i')*k+words)
        offset+=16*k
    return np.hstack(parts)
def train(names,grids,targets,idx,steps=18):
    # Minimize ||XW - (Y-mu)||^2 + 8||W||^2 by diagonally preconditioned CG.
    cols=sum(16*sizes[n] for n in names)
    x=np.concatenate([design(g,names,p) for g,p in zip(grids,idx)])
    n,m=x.shape
    mat=sparse.csr_matrix((np.ones(n*m,'f'),x.ravel(),np.arange(n+1,dtype='i')*m),shape=(n,cols))
    trans=mat.T.tocsr()
    y=np.concatenate([tile(a)[p] for a,p in zip(targets,idx)]).astype('f')
    mu=y.mean(0,dtype='d').astype('f')
    y-=mu
    penalty=8.
    diag=(np.diff(trans.indptr).astype('f')[:,None]+penalty)
    w=np.zeros((cols,27),'f')
    r=trans@y;z=r/diag;p=z.copy()
    def dot(a,b):return np.einsum('ij,ij->j',a,b)
    rz=dot(r,z)
    for step in range(steps):
        ap=trans@(mat@p)+penalty*p
        alpha=rz/np.maximum(dot(p,ap),1e-9)
        w+=p*alpha;r-=ap*alpha
        z=r/diag;new=dot(r,z)
        p=z+p*(new/np.maximum(rz,1e-9));rz=new
    assert np.isfinite(w).all()
    return w,mu
def decode(grids,names,weights):
    w,mu=weights
    q=design(grids,names,np.arange(3136))
    return np.clip(frame(w[q].sum(1)+mu),0,255).round().astype('uint8')
def metrics(img,true):
    a=img.astype('f');b=true.astype('f')
    mse=float(((a-b)**2).mean())
    x=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);y=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
    def blur(t):return cv2.GaussianBlur(t,(11,11),1.5)
    m=blur(x);n=blur(y)
    s=((2*m*n+6.5025)*(2*(blur(x*y)-m*n)+58.5225))/((m*m+n*n+6.5025)*(blur(x*x)-m*m+blur(y*y)-n*n+58.5225))
    return [float(10*np.log10(255**2/mse)),float(s.mean()),float(np.mean(np.abs(x-y)))]
def main():
    groups=load('groups');trainids=groups['discover'];ids=groups['validate']
    assert not set(trainids)&set(ids)
    train_grids=[code(i) for i in trainids];targets=[target(i) for i in trainids]
    test=[code(i) for i in ids];truth=[target(i) for i in ids]
    log('encoded',len(test))
    rng=np.random.default_rng(8217)
    idx=[rng.choice(3136,768,replace=False) for _ in trainids]
    per={};preview={}
    def record(key,imgs):
        per[key]=[metrics(a,b) for a,b in zip(imgs,truth)]
        log(key,np.mean(per[key],axis=0))
        preview[key]=np.stack(imgs)
    record('constant',[np.broadcast_to(np.mean(targets,axis=(0,1,2)).astype('uint8'),(168,168,3))]*len(ids))
    for k in ('L0','L1','L2','L0+L1'):
        names=k.split('+')
        weights=train(names,train_grids,targets,idx)
        np.savez_compressed(root/(k+'.npz'),weight=weights[0],mu=weights[1])
        record(k,[decode(g,names,weights) for g in test])
        if k=='L0':
            record('shuffled',[decode({'L0':rng.permutation(g['L0'].ravel()).reshape(53,53)},names,weights) for g in test])
        np.savez_compressed(root/'preview.npz',ids=ids,**preview)
        (root/'metrics.json').write_text(json.dumps({'ids':ids,'columns':['PSNR_rgb_dB','SSIM_luma','MAE_luma'],'results':per}))
if __name__=='__main__':main()
