"""Register two object appearances and integrate a field of locally selected edges."""
import numpy as np,cv2 as cv,zipfile,base64
from functools import lru_cache
from vista import Vista
from flow import solve,extend,FULL
from mathops import distance,blur,warp
from relief import paths
from framing import arrange

METHODS=['vista','solo','mean','alloy','frame','joint']
N=192
@lru_cache(2)
def bank(extra):return zipfile.ZipFile('regions.zip' if extra else 'atlas.zip')
def encoded(key):return bank(int(key)>=100000000).read(str(key)+'.webp')
def raw(lib,key):
    data=base64.b64decode(lib.p['photos'][str(key)]) if hasattr(lib,'p') else encoded(key)
    return cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR).astype('f')
def gray(x):return cv.cvtColor(x,cv.COLOR_BGR2GRAY)
def registration(lib,q):
    a,b=q['donors']
    s=q['fusion']['shape']
    x,y=raw(lib,a),raw(lib,b)
    u,v=[paths(lib.get(k)['outline'])>0 for k in (a,b)]
    if q.get('mend'):
        from mend import restore
        x,u=restore(x,u,q['mend'][0],a)
        y,v=restore(y,v,q['mend'][1],b)
    if q['reflect']:y=y[:,::-1].copy();v=v[:,::-1].copy()
    # Inverse silhouette flows toward a common intermediate coordinate frame.
    fa=FULL+(1-s)*solve(v,u)
    fb=FULL+s*solve(u,v)
    def move(m,f):
        return cv.remap(distance(m),f,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=-8)
    da,db=move(u,fa),move(v,fb)
    # Truncate distances so small details survive discrepancies in the two outlines.
    mask=(s*np.clip(da,-10,10)+(1-s)*np.clip(db,-10,10))>0
    if mask.sum()<50:mask=da>0 if s>=.5 else db>0
    x=warp(extend(x,u),fa);y=warp(extend(y,v),fb)
    # Refine the internal registration with a bounded classical optical flow.
    def guide(z):
        h=gray(z)
        return np.clip(h-blur(h,6)+128,0,255).astype('uint8')
    f=cv.calcOpticalFlowFarneback(guide(x),guide(y),None,.5,3,21,3,7,1.5,0)
    f=blur(f,3.0)
    f*=np.minimum(1.,8/np.maximum(.01,np.linalg.norm(f,axis=2)))[:,:,None]
    f*=np.clip(np.minimum(da,db)/7,0,1)[:,:,None]
    return warp(x,FULL-(1-s)*f),warp(y,FULL+s*f),mask,da,db

def energy(z):
    h=gray(z)
    dx=cv.Sobel(h,cv.CV_32F,1,0)
    dy=cv.Sobel(h,cv.CV_32F,0,1)
    return np.log(64+blur(dx*dx+dy*dy,3.1))
def ownership(x,y,mask,da,db,q):
    rng=np.random.default_rng(q['grain_seed']+71121)
    noise=cv.resize(rng.normal(size=(5,5)).astype('f'),(N,N),interpolation=cv.INTER_CUBIC)
    h=energy(x)-energy(y)+.75*noise+.18*np.clip(da-db,-9,9)
    f=q['fusion']['share']
    pivot=np.quantile(h[mask],1-f)
    return (.5+.5*np.tanh(1.9*(h-pivot))).astype('f')

@lru_cache(1)
def spectrum():
    w=(2-2*np.cos(np.pi*np.arange(N)/N)).astype('f')
    return w[:,None]+w[None,:]
def integrate(x,y,w,mix,screen=.012):
    # Minimize ||grad(I)-G||^2 + screen*||I-mix||^2 with natural boundaries.
    rhs=screen*mix
    for axis in (0,1):
        l,r=(np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:])
        t=.5*(w[l]+w[r])[:,:,None]
        g=t*(x[r]-x[l])+(1-t)*(y[r]-y[l])
        rhs[l]-=g;rhs[r]+=g
    return np.stack([cv.idct(cv.dct(c)/(spectrum()+screen)) for c in cv.split(rhs)],2)

def anchor(x,y,w,mask,share):
    """Separate coarse chroma from edges. Favor one spatially coherent set of contours."""
    base=blur(y,5.)
    a=blur(x,5.)
    hi=y-blur(y,1.4)
    other=x-blur(x,1.4)
    mid=y-base-hi
    alt=x-a-other
    # Mid-scale edges survive unless both surfaces agree or the main surface is flat.
    ey=blur(gray(mid)**2,2.6)
    ex=blur(gray(alt)**2,2.6)
    cor=blur(gray(mid)*gray(alt),2.6)/np.sqrt((36+ey)*(36+ex))
    same=np.clip(cor,0,1)
    flat=1/(1+ey/48.)
    amount=((.12+.34*w)*(.14+.86*np.maximum(same,flat)))[:,:,None]
    # Transfer another source's palette and broad shading without its displaced boundaries.
    mu=base[mask].mean(0)
    target=a[mask].mean(0)
    scale=np.clip((a[mask].std(0)+8)/(base[mask].std(0)+8),.64,1.56)
    dyed=(base-mu)*scale+target
    low=base+share*(.70*(dyed-base)+.30*(a-base))
    detail=mid+amount*(alt-mid)
    fine=(.84-.10*w[:,:,None])*hi+(.14+.36*w[:,:,None])*other
    return low+detail+fine

def material(lib,q):
    x,y,mask,da,db=registration(lib,q)
    op=q['fusion'];f=op['share']
    mix=f*x+(1-f)*y
    w=ownership(x,y,mask,da,db,q)
    if op['rule']=='anchor':pic=anchor(x,y,w,mask,f)
    elif op['rule']=='solo':pic=y
    elif op['rule']=='mean':pic=mix
    else:
        pic=integrate(x,y,w,mix)
        # Restore contrast using the within-mask spread of both parents.
        g=gray(pic)[mask].std()
        target=f*gray(x)[mask].std()+(1-f)*gray(y)[mask].std()
        center=pic[mask].mean(0)
        pic=center+(pic-center)*np.clip(target/max(1.,g),.93,1.32)
    return np.clip(pic,0,255).astype('f'),mask,x,y,w

def form(lib,q):
    z,mask,_,_,_=material(lib,q)
    if 'light85' in q:
        from pigment import dye
        z=dye(z,mask,q)
    return z,mask,q['fusion']['shape']

class Alloy(Vista):
    def __init__(self,method='joint'):
        if method not in METHODS:raise ValueError(method)
        super().__init__()
        self.method71=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        m=p['method71']=self.method71
        if m=='vista':return p
        for q in p['layers']:
            if 'figure' in q:continue
            rng=np.random.default_rng(q['grain_seed']+710423)
            q['fusion']=dict(shape=round(float(rng.uniform(.38,.62)),6),
                share=round(float(rng.uniform(.44,.56)),6),
                rule='solo' if m in ('solo','frame') else 'mean' if m=='mean' else 'alloy')
        if m in ('frame','joint'):arrange(self.lib,p)
        return p
