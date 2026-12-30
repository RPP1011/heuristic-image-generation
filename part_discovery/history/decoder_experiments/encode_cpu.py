"""CPU replay of hard visual word grids. Preserve view and lattice coordinates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,cv2,time,sys,json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
cv2.setNumThreads(1)
S=(60,84,120,168)
D={k:a.astype('f') for k,a in np.load('encoder.npz').items()}
V={k:a.astype('f') for k,a in np.load('vocabulary.npz').items()}
@lru_cache(None)
def matrix(n,m):
    s=n/m
    delta=(np.arange(m,dtype='f')-(m-1)/2)[:,None]*s-(np.arange(n,dtype='f')-(n-1)/2)
    z=(s-abs(delta)).clip(0)
    return half(z/z.sum(1,keepdims=True))
def half(a):return a.astype('e').astype('f')
def scale(x,m):
    n=len(x);w=matrix(n,m)
    a=half(w@x.reshape(n,-1)).reshape(m,n,-1)
    return half(a.transpose(0,2,1)@w.T).transpose(0,2,1)
D['w']=half(D['w'])
def words(img,s):
    rgb=scale(img,s)
    gray=rgb.sum(2)
    dx=np.zeros_like(gray);dy=np.zeros_like(gray)
    dx[:,1:-1]=(gray[:,2:]-gray[:,:-2])/3
    dy[1:-1]=(gray[2:]-gray[:-2])/3
    phase=np.arctan2(dy,dx)*(4/np.pi)+8
    mag=(dx*dx+dy*dy)**.5
    j=phase.astype('i');f=(phase-j)*mag
    hist=np.zeros((s*s,11),'f');ii=np.arange(s*s)
    hist[ii,j.ravel()%8]=(mag-f).ravel()
    hist[ii,(j.ravel()+1)%8]=f.ravel()
    hist[:,8:]=rgb.reshape(-1,3)
    a=scale(half(hist).reshape(s,s,11),s//3)
    q=np.lib.stride_tricks.sliding_window_view(a,(4,4),axis=(0,1)).transpose(0,1,3,4,2).reshape(-1,4,4,11)
    h=q[...,:8].reshape(-1,128)
    h=half(np.sqrt(half(h/(half(half(h.sum(1,keepdims=True))+32)))))
    h=half(h@D['w'])+D['b']
    rgb=half(q[...,8:].reshape(-1,2,2,2,2,3).mean((2,4)))
    r,g,b=rgb.reshape(-1,4,3).transpose(2,0,1)
    a,b,c,d=np.stack([(r+g+b)/3,(r-g)*2,(r+g-2*b)*.75],2).transpose(1,0,2)
    col=np.hstack([(a+b+c+d)/200,(a+b-c-d)/48,(a+c-b-d)/48])
    z=np.hstack([h,(col-D['off'][:9])/D['sig'][:9]]).clip(-4,4)
    score=half(np.hstack([z,z*z]))@D['coef']+D['bias']
    n=s//3-3
    return score.argmax(1).reshape(n,n).astype('int16')
def composite(a):
    p=np.lib.stride_tricks.sliding_window_view(a,(5,5))[...,::2,::2]
    r=half(V['w0'][p].reshape(-1,216)/3)
    score=r@V['c1'].T
    idx=score.argmax(1)
    return idx.astype('int16').reshape(p.shape[:2]),score[:,1593].reshape(p.shape[:2])
def process(i):
    path=Path('cache')/(str(i)+'.npz')
    if path.exists():return
    src=cv2.imread('photos/'+str(i)+'.jpg',cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    img=cv2.resize(src,(192,192),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')
    out={}
    for s in S:
        a=words(img,s);b,v=composite(a)
        out['a'+str(s)]=a;out['b'+str(s)]=b
        out['p'+str(s)]=v.astype('e')
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**out);tmp.replace(path)
def main():
    Path('cache').mkdir(exist_ok=True)
    pool=ProcessPoolExecutor(int(os.getenv('WORKERS','5')))
    start=time.monotonic()
    while True:
        existing=set(int(p.stem) for p in Path('cache').glob('*.npz') if p.stem.isdigit())
        ready=set(int(p.stem) for p in Path('photos').glob('*.jpg'))
        todo=sorted(ready-existing)
        if not todo:
            if '--watch' not in sys.argv or len(existing)>=2101:break
            time.sleep(3);continue
        for j,_ in enumerate(pool.map(process,todo,chunksize=3),1):
            if j%50==0 or j==len(todo):print(len(existing)+j,'cached',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
