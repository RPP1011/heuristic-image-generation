"""Render a portable program. All geometry and depth decisions precede rasterization."""
import numpy as np,cv2 as cv,zipfile,base64
from functools import lru_cache
from back import synthesize,blur
from parse import COLORS
cv.setNumThreads(1)
@lru_cache(1)
def bank():return zipfile.ZipFile('pieces.zip')
def raw(p,i):
    def decode(ext,mode):
        k=str(i)+'.'+ext
        b=base64.b64decode(p['pieces'][k]) if 'pieces' in p else bank().read(k)
        return cv.imdecode(np.frombuffer(b,np.uint8),mode)
    labels=decode('png',0)
    return cv.resize(decode('webp',1),labels.shape[::-1],interpolation=cv.INTER_CUBIC),labels
def cut(t,src):
    im,labels=src
    x,y,w,h=t['rect'];k=t['region']
    roi=im[y:y+h,x:x+w].copy()
    alpha=(labels[y:y+h,x:x+w]==k).astype('uint8')
    assert alpha.any()
    # Extend interior color to the outline so the masked black field never bleeds into a contour.
    safe=cv.erode(alpha,np.ones((5,5),'uint8'),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    if safe.sum()<.35*alpha.sum():safe=alpha>0
    _,index=cv.distanceTransformWithLabels((~safe).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    rgb=roi[safe][index-1]
    scale=1024*t['extent']/max(w,h)
    size=max(1,round(scale*w)),max(1,round(scale*h))
    x=round(1024*t['x']-size[0]*.5);y=round(1024*t['y']-size[1]*.5)
    a=cv.resize(alpha.astype('f'),size,interpolation=cv.INTER_LINEAR if scale>=1 else cv.INTER_AREA)
    rgb=cv.resize(rgb,size,interpolation=cv.INTER_CUBIC)
    return rgb,a,x,y
def tone(rgb,a,t,lit,light):
    u=rgb.astype('f')
    if t.get('tone'):
        goal=np.array(COLORS[t['tone']],'f')
        avg=u[a>.45].mean(0) if a.max()>.45 else u.mean((0,1))
        lum=cv.cvtColor(u,cv.COLOR_BGR2GRAY)
        painted=(lum-avg.mean())[:,:,None]*.84+goal
        u=.53*u+.47*painted
    if lit:
        avg=u.mean((0,1))
        brightness=np.clip((light.mean()-avg.mean())*.19,-25,25)
        cast=np.clip(light-light.mean(),-34,34)
        u+=brightness+.47*cast
        u*=np.linspace(1.06,.89,len(u),dtype='f')[:,None,None]
    return np.clip(u,0,255)
def printwork(im,seed):
    # Joint luminance bands, colored edges, a small registration drift and paper grain.
    rng=np.random.default_rng(seed+8743)
    u=cv.resize(im,(576,576),interpolation=cv.INTER_AREA)
    u=cv.bilateralFilter(u,7,32,4).astype('f')
    v=cv.cvtColor(u,cv.COLOR_BGR2GRAY)
    dark=np.maximum(0,blur(v,1.55)-v)
    soft=blur(v,3.7)
    val=v+.38*(v-soft)-.85*np.minimum(32,dark)
    step=25
    val=val-.86*step*np.sin(2*np.pi*val/step)/(2*np.pi)
    # Rebuild chroma and intensity in a shared print palette.
    chroma=u-v[:,:,None]
    mixed=val[:,:,None]+1.19*chroma
    palette=np.stack([np.interp(val,[0,50,175,255],r) for r in
        ([43,69,165,218],[30,52,170,241],[20,42,188,255])],axis=2).astype('f')
    cols=np.clip(.55*mixed+.45*(palette+.91*chroma),0,255).astype('uint8')
    ink=cv.resize(cols,(1024,1024),interpolation=cv.INTER_CUBIC)
    shift=cv.resize(rng.normal(0,.68,(147,147,2)).astype('f'),(1024,1024),interpolation=cv.INTER_CUBIC)
    y,x=np.indices((1024,1024),dtype='f')
    out=cv.remap(ink,x+shift[:,:,0],y+shift[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    grain=rng.normal(0,2.05,(1024,1024)).astype('f')+1.15*np.sin(.5*x+.86*y)
    return np.clip(out.astype('f')+grain[:,:,None],0,255).astype('uint8')
def render(p,audit=False):
    lit=True
    if p.get('backdrop'):
        bg,a,b,ma,mb,mix,stats=synthesize(p)
    else:
        stats={};a=b=None
    if p.get('atlas'):
        from atlas import quilt
        field,owner,shares=quilt(p)
        if p.get('backdrop'):
            bg=.64*bg+.36*blur(field,2.8)
        else:
            bg=field
        stats['mean']=bg.mean((0,1)).round(3).tolist()
        stats['tiles']=shares
    p['stats']=stats
    light=np.asarray(stats['mean'],'f')
    layers=p['layers'];cache={};parts={}
    shadow=np.zeros((240,240),'f')
    for j,q in enumerate(layers):
        if q.get('hidden'):continue
        i=q['source']
        if i not in cache:cache[i]=raw(p,i)
        parts[j]=cut(q,cache[i])
        if q.get('unknown'):
            from complete import recover
            parts[j]=recover(q,cache[i],parts[j],p)
        _,mask,x,y=parts[j];h,w=mask.shape
        if lit and q['y']+h/2048>.43:
            near=np.where(mask[int(.9*h):].max(0)>.35)[0]
            if len(near):
                cx=round((x+np.mean(near))*240/1024)
                cv.ellipse(shadow,(cx,round((y+h)*240/1024)),(max(2,round(.108*w)),max(1,round(.009*h))),0,0,360,.46,-1)
    if lit:bg*=1-blur(shadow,2.6)[:,:,None]
    canvas=cv.resize(bg,(1024,1024),interpolation=cv.INTER_CUBIC)
    ids=np.zeros((1024,1024),'uint8');audit_rows=[]
    for j in sorted(parts,key=lambda j:(layers[j]['depth'],j)):
        t=layers[j];rgb,mask,x,y=parts[j]
        h,w=mask.shape
        col=tone(rgb,mask,t,lit,light)
        if lit:mask=blur(mask,.76)
        row=slice(max(y,0),min(y+h,1024));c=slice(max(x,0),min(x+w,1024))
        region=canvas[row,c]
        if not region.size:continue
        ry,rx=max(0,-y),max(0,-x)
        cutout=np.s_[ry:ry+len(region),rx:rx+region.shape[1]]
        opacity=mask[cutout][:,:,None]
        region[:]=region*(1-opacity)+col[cutout]*opacity
        ids[row,c][opacity[:,:,0]>.5]=j+1
        audit_rows.append(dict(index=j,area=int((mask>.5).sum())))
    im=np.clip(canvas,0,255).astype('uint8')
    im=printwork(im,p['seed'])
    for r in audit_rows:r['visible']=int((ids==r['index']+1).sum())
    p['coverage']=audit_rows
    if audit:return im,ids,parts,(bg,a,b)
    return im
def encode(im):
    ok,b=cv.imencode('.png',im,[cv.IMWRITE_PNG_COMPRESSION,1]);assert ok
    return b.tobytes()
