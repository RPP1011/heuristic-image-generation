"""Warp, fill and stylize scenery. Transfer measured illumination without transferring instance pixels."""
import cv2 as cv,numpy as np
from atmosphere import raw,X,Y,N,blur

def dye(z,mask,q):
    a=q.get('light85')
    if not a or not mask.any():return z
    obj=np.asarray(a['color'],'f');env=np.asarray(a['surround'],'f')
    orig=z[mask].astype('f')
    mean=orig.mean(0)
    target=.67*obj+.33*env
    tone=target.mean()-mean.mean()
    tint=(target-target.mean())-(mean-mean.mean())
    shift=.36*np.clip(tone,-85,85)+(.08 if q.get('tone') else .4)*np.clip(tint,-55,55)
    spread=.60+.4*np.clip(a['spread']/max(10,orig.mean(1).std()),.55,1.6)
    grad=np.linspace(-.5,.5,z.shape[1],dtype='f')[None,:,None]*np.clip(a['slope'],-55,55)*.74
    return np.clip((z.astype('f')-mean)*spread+mean+shift+grad,0,255).astype(z.dtype)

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
def background(p):
    v=p['backdrop']
    z,a,b,ma,mb,mix,stats=synthesize(p)
    v['stats']=stats
    if p.get('night'):z=z*np.array([.58,.42,.32],dtype='f')+[24,14,9]
    if v['lit']:
        # Soft contact shadows near the transferred foot or base location.
        mask=np.zeros((N,N),'f')
        for l in p['layers']:
            d=l['extent']
            if 'figure' in l:
                y=max(x[1] for x in l['figure']['xy'])/1024
            else:
                s=l['fusion']['shape']
                aspect=np.exp(np.dot([s,1-s],np.log(l['source_ratios'])))
                y=l['y']+d*.46*min(1,1/aspect)
            if p['setting']!='sky':
                cv.ellipse(mask,(round(l['x']*N),round(y*N)),(max(3,round(N*d*.38)),max(2,round(N*d*.054))),0,0,360,.46,-1)
        z*=1-blur(mask,3)[:,:,None]
    return cv.resize(np.clip(z,0,255).astype('uint8'),(1024,1024),interpolation=cv.INTER_CUBIC),tuple(int(t*.26) for t in z.mean((0,1)))
def style(im,p):
    v=p.get('backdrop')
    if not v or not v.get('joint') or not v['lit'] or p.get('plain84'):return im
    # Both foreground and ground share one paper and pigment response.
    avg=np.array(v['stats']['mean'],'f')
    lut=np.arange(256,dtype='f')[:,None]
    ink=lut+6*np.sin((lut-126)*.024)+1.9*np.sin(lut*.19)
    lut=np.clip(ink*.963+avg*.037+[0,2,5],0,255).astype('uint8')
    return cv.LUT(im,lut.reshape(256,1,3))
