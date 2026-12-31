"""Compose several incomplete masked scenery observations into one new background."""
import base64,zipfile
from functools import lru_cache
import cv2 as cv,numpy as np
N=240
Y,X=np.indices((N,N),dtype='f')/(N-1)
@lru_cache(1)
def bank():return zipfile.ZipFile('plates.zip')
def embed(p):
    v=p['backdrop']
    p['patches']={k:base64.b64encode(bank().read(k)).decode() for r in v['sources'] for k in [str(r['id'])+'.webp',str(r['id'])+'.png']}
def raw(p,r):
    def get(s,mode):
        k=str(r['id'])+'.'+s
        b=base64.b64decode(p['patches'][k]) if 'patches' in p else bank().read(k)
        return cv.imdecode(np.frombuffer(b,np.uint8),mode)
    return get('webp',1),get('png',0)>0
def blur(x,k):return cv.GaussianBlur(x,(0,0),k)
def sample(p,j,rng):
    v=p['backdrop'];s=v['sources'][j]
    img,mask=raw(p,s)
    # Harmonic extension of unobserved colors only. Never sample the removed subject.
    small=cv.resize(img,(80,80),interpolation=cv.INTER_AREA)
    missing=cv.resize((~mask).astype('uint8')*255,(80,80),interpolation=cv.INTER_AREA)>0
    fill=cv.resize(cv.inpaint(small,missing.astype('uint8'),3,cv.INPAINT_NS),(160,160))
    rgb=np.where(mask[:,:,None],img,fill)
    x=(X-.5)*.97+.5+v['offset']
    if s['flip']:x=1-x
    h=v['horizon'];b=s['cut']
    y=np.where(Y<h,Y*b/h,b+(Y-h)*(1-b)/(1-h))
    flow=cv.resize(rng.normal(0,.012,(5,5,2)).astype('f'),(N,N),interpolation=cv.INTER_CUBIC)
    uv=(np.stack([x,y],2)+flow)*159
    def warp(z):return cv.remap(z,uv,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101).astype('f')
    return warp(rgb),warp(mask.astype('f'))
def synthesize(p):
    v=p['backdrop'];rng=np.random.default_rng(v['seed'])
    (a,ma),(b,mb)=[sample(p,j,rng) for j in range(2)]
    # Keep only one set of high frequency edges. Use the second source for a low frequency color wash.
    mix=.22+.3*blur((1-ma)*mb,5)
    wash=blur(b,5.5)
    z=(1-mix[:,:,None])*a+mix[:,:,None]*wash
    m=cv.resize(z,(144,144),interpolation=cv.INTER_AREA)
    base=cv.resize(cv.bilateralFilter(m,7,26,3),(N,N),interpolation=cv.INTER_CUBIC)
    val=cv.cvtColor(base,cv.COLOR_BGR2GRAY)
    line=np.clip(blur(val,1.9)-val,0,35)
    flat=base+.32*(base-blur(base,4.4))
    flat-=line[:,:,None]*.53
    flat+=2*np.sin(flat*.23)
    stats=dict(shares=[round(1-float(mix.mean()),5),round(float(mix.mean()),5)],
        extrapolated=round(float(((ma<.5)&(mb<.5)).mean()),5),mean=flat.mean((0,1)).round(3).tolist())
    return flat,a,b,ma,mb,mix,stats
