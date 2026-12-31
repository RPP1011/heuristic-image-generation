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
def warp(p,r,rng):
    v=p['backdrop'];img,valid=raw(p,r)
    # Constrain the inpainting to labeled background colors. Distance also gives confidence.
    dist,idx=cv.distanceTransformWithLabels((~valid).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    fill=img[valid][idx-1]
    h=v['horizon'];cut=r['cut']
    u=np.where(Y<=h,Y*cut/h,cut+(Y-h)*(1-cut)/(1-h))
    x=(X-.5)*rng.uniform(.81,1.03)+rng.uniform(.44,.56)
    if r['flip']:x=1-x
    noise=cv.resize(rng.normal(0,.017,(4,5,2)).astype('f'),(N,N),interpolation=cv.INTER_CUBIC)
    grid=159*(np.stack([x,u],axis=2)+noise)
    def sample(a):return cv.remap(a,grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    w=sample(dist)
    return sample(fill).astype('f'),w

def blur(x,k):return cv.GaussianBlur(x,(0,0),k)
def synthesize(p,diagnostic=False):
    v=p['backdrop'];rng=np.random.default_rng(v['seed'])
    pairs=[warp(p,r,rng) for r in v['sources']]
    layers=np.stack([q[0] for q in pairs])
    gap=np.stack([q[1] for q in pairs])
    # Smooth confidence steers structure toward occupied regions. Separate low and high frequencies.
    scores=[]
    for i,d in enumerate(gap):
        field=cv.resize(rng.standard_normal((4,4)).astype('f'),(N,N),interpolation=cv.INTER_CUBIC)
        scores.append((1.10-.45*i)+.88*field-.32*blur(d,2.7)-.44*np.minimum(d,1.))
    logits=np.stack(scores).astype('f')
    w=np.exp(logits-logits.max(0))
    soft=w/w.sum(0)
    hard=w**3.6;hard/=hard.sum(0)
    detail=np.stack([blur(t,1.4) for t in hard])
    coarse=np.stack([blur(t,4.8) for t in soft])
    lows=np.stack([blur(t,3.4) for t in layers])
    chroma=(coarse[:,:,:,None]*lows).sum(0)
    structure=(detail[:,:,:,None]*(layers-lows)).sum(0)
    # Where every photo had a missing subject, suppress streaks from extrapolated pixels.
    distance=cv.resize(cv.resize(gap.min(0),(48,48),interpolation=cv.INTER_AREA),(N,N))
    confidence=np.exp(-distance/8)
    mix=np.clip(distance/12,0,1)[:,:,None]
    out=chroma*(1-mix)+blur(chroma,6)*mix+1.14*structure*confidence[:,:,None]
    contrast=cv.resize(blur(cv.resize(out,(60,60)),5),(N,N))
    out+=.14*(out-contrast)
    stats=dict(shares=coarse.mean((1,2)).round(5).tolist(),extrapolated=round(float((gap.min(0)>0).mean()),5),
               mean=out.mean((0,1)).round(3).tolist())
    if diagnostic:return out,layers,gap,coarse,stats
    v['stats']=stats
    return out

def background(p):
    v=p['backdrop'];out=synthesize(p)
    if p.get('night'):out=out*np.array([.58,.42,.32],dtype='f')+[24,14,9]
    if v['lit']:
        # A soft cast shadow anchored at the foot of each layer.
        shade=np.zeros((N,N),'f')
        left=float(out[:,:N//2].mean())-float(out[:,N//2:].mean())
        v['light']=round(float(np.tanh(left/36)),4)
        if p['setting']!='sky':
            for q in p['layers']:
                d=q['extent'];x=q['x'];y=q['y']
                if 'figure' in q:y=np.max(np.array(q['figure']['xy'])[:,1])/1024
                else:
                    a=q['fusion']['shape'];aspect=np.exp(np.dot([a,1-a],np.log(q['source_ratios'])))
                    y+=.46*d*min(1.,1/aspect)
                center=(round(N*(x+.14*v['light']*d)),round(N*y))
                cv.ellipse(shade,center,(max(3,round(N*.46*d)),max(2,round(N*.064*d))),0,0,360,.36,-1)
        out*=1-blur(shade,4)[:,:,None]
    ink=tuple(int(t*.28) for t in out.mean((0,1)))
    return cv.resize(np.clip(out,0,255).astype('uint8'),(1024,1024),interpolation=cv.INTER_CUBIC),ink

def grade(im,p):
    v=p.get('backdrop')
    if not v or not v['lit'] or p.get('plain84'):return im
    m=np.array(v['stats']['mean'],'f')
    gains=1+np.clip((m-m.mean())/450,-.10,.10)
    y,x=np.indices((128,128),dtype='f')/127-.5
    gain=1.055-.24*(x*x+y*y)-.16*x*v['light']+.04*np.clip((m.mean()-120)/60,-1,1)
    z=im.astype('f')*cv.resize(gain,(1024,1024))[:,:,None]
    z=z*gains+.055*(m-z)
    return np.clip(z,0,255).astype('uint8')
