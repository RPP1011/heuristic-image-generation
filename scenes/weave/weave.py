"""A quantized composition guide plus an overlapping pyramid of patches from two other images."""
from plan import *
from acquire import filename
from scipy.spatial import cKDTree
import cv2 as cv
import numpy as np
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
def zoom(x,n):
    return cv.resize(x,(n,n),interpolation=cv.INTER_AREA if x.shape[0]>n else cv.INTER_CUBIC)
def square(x):
    h,w=x.shape[:2]
    a=min(h,w)
    return x[(h-a)//2:(h+a)//2,(w-a)//2:(w+a)//2]
def image(i):
    a=cv.imread(str(filename(i)),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    if a is None:raise FileNotFoundError(filename(i))
    return square(a).astype(np.float32)
def pixels(x):return np.clip(np.rint(x),0,255).astype(np.uint8)
def gray(x):return cv.cvtColor(x,cv.COLOR_BGR2GRAY)
def encode(x):
    return cv.imencode('.png',pixels(x),[cv.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
def guide(source,n,seed):
    # This is the only path from the first photograph to the synthesizer.
    # Quantize before geometric operations. Never consult source detail afterward.
    a=np.rint(zoom(source,n)/8)*8
    rng=np.random.default_rng(seed)
    Y,X=np.mgrid[:n,:n].astype('f')
    flow=zoom(rng.uniform(-1,1,(5,5,2)).astype('f'),n)*(.024*n)
    center=(n-1)/2
    scale=rng.uniform(.86,.955)
    X=(X-center)*scale+center+flow[:,:,0]
    Y=(Y-center)*scale+center+flow[:,:,1]
    return cv.remap(a,X,Y,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
def palette(g,samples,weight):
    # Transport each color channel's central quantiles, limiting extreme corrections.
    xs=np.concatenate([zoom(t,64).reshape(-1,3) for t in samples])
    q=np.linspace(0,1,17)
    out=[]
    for c in range(3):
        b=g[:,:,c]
        u,k=np.unique(np.quantile(b,q),return_index=True)
        v=np.quantile(xs[:,c],q)[k]
        out.append(b+weight*np.clip(np.interp(b,u,v)-b,-55,55))
    return np.stack(out,-1).astype('f')
def patches(x):
    # For n×n data, centers run from 0 through n at stride 8.
    padded=cv.copyMakeBorder(x,8,8,8,8,cv.BORDER_REFLECT_101)
    return np.lib.stride_tricks.sliding_window_view(padded,(16,16))[::8,::8]
def describe(x):
    y=gray(x)
    pad=cv.copyMakeBorder(y,8,8,8,8,cv.BORDER_REFLECT_101)
    a=cv.resize(pad,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
    P=np.lib.stride_tricks.sliding_window_view(a,(4,4))[::2,::2].reshape(-1,16)
    m=P.mean(1,keepdims=True)
    centered=P-m
    contrast=np.sqrt((centered**2).mean(1,keepdims=True)+5)
    # DCT signatures of intensity, edge orientation, curvature and local spread.
    return np.column_stack([m*.17,contrast*.9,centered@BASIS.T/(1+.026*contrast)])
C=cv.dct(np.eye(4,dtype='f'),flags=cv.DCT_ROWS).T
BASIS=np.stack([np.outer(C[i],C[j]).ravel() for i,j in [(1,0),(0,1),(1,1),(2,0),(0,2),(2,1),(1,2)]])
win=np.sin(np.pi*(np.arange(16)+.5)/16)**2
WINDOW=np.outer(win,win).astype('f')
def level(canvas,donors,rng,n,record=False):
    # Match the low-pass versions of donor patches, then transplant their missing band.
    base=zoom(canvas,n)
    low=[zoom(zoom(d,n//2),n) for d in donors]
    library=np.concatenate([describe(d) for d in low])
    bands=np.concatenate([patches(gray(zoom(d,n))-gray(lo)).reshape(-1,16,16) for d,lo in zip(donors,low)])
    Q=describe(base)
    distances,idx=cKDTree(library).query(Q,k=4,eps=.25)
    cost=distances+rng.random(idx.shape)*(.8+.14*distances[:,:1])
    choice=idx[np.arange(len(Q)),cost.argmin(1)]
    side=n//8+1
    patch=bands[choice].reshape(side,side,16,16)*WINDOW
    field=np.zeros((n+16,n+16),'f')
    for dy in [0,8]:
        for dx in [0,8]:
            sub=patch[:,:,dy:dy+8,dx:dx+8].transpose(0,2,1,3).reshape(n+8,n+8)
            field[dy:dy+n+8,dx:dx+n+8]+=sub
    field=field[8:-8,8:-8]
    # Keep coarse contours clear when a match contains excessive contrast.
    field=35*np.tanh(field/30)
    out=base+field[:,:,None]
    notes=dict(size=n,patches=len(Q),distinct=len(np.unique(choice)),first=int((choice<len(Q)).sum()),
               rms=round(float(np.sqrt(np.mean(field**2))),4),map_sha256=sha(choice.astype('<u4').tobytes()))
    if record:notes['map']=choice.tolist()
    return out,notes
def synthesize(ids,seed,budget=128,strength=1.,color=.32,record=False):
    assert len(set(ids))==3 and budget in (32,64,128,256)
    g=guide(image(ids[0]),budget,seed)
    ds=[image(i) for i in ids[1:]]
    return decode(g,ds,seed,strength,color,record)
def decode(g,ds,seed,strength=1.,color=.32,record=False):
    rng=np.random.default_rng(seed+21)
    base=palette(g,ds,color)
    a=base.copy()
    info=[]
    while len(a)<1024:
        a,report=level(a,ds,rng,len(a)*2,record)
        info.append(report)
    flat=zoom(base,1024)
    return pixels(flat+strength*(a-flat)),info
