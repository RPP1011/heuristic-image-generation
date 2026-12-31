"""Estimate hidden coverage and appearance using only the observed part and other photographs."""
import cv2 as cv,numpy as np

def resize(x,size):
    return cv.resize(x,size,interpolation=cv.INTER_AREA if size[1]<x.shape[0] else cv.INTER_LINEAR)

def extend(rgb,mask):
    if not mask.any():return np.zeros_like(rgb)
    _,ids=cv.distanceTransformWithLabels((~mask).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    return rgb[mask][ids-1]

def closing(v):
    # Close gaps at three widths. Reflection padding is disabled.
    s=max(2,round(min(v.shape)*.19))
    a=np.pad(v.astype('uint8'),s)
    return cv.morphologyEx(a,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*s+1,2*s+1)))[s:-s,s:-s]>0

def vote(src,visible,unknown,neighbors,material):
    from paint import raw
    h,w=visible.shape
    preview=extend(src,visible)
    stats=src[visible].astype('f')
    if not neighbors or not len(stats):return closing(visible),preview,preview
    total=0.;mass=np.zeros((h,w),'f');weight=mass.copy();surface=np.zeros((h,w,3),'f')
    mean=stats.mean(0);dev=stats.std(0)
    for j,q in enumerate(neighbors):
        rgb,lab=raw(material,q['source'])
        x,y,b,d=q['rect']
        matte=lab[y:y+d,x:x+b]==q['region']
        color=rgb[y:y+d,x:x+b]
        if q['flip']:matte=matte[:,::-1];color=color[:,::-1]
        boost=float(np.exp(8*(q['score']-neighbors[0]['score'])))
        alpha=resize(matte.astype('f'),(w,h))
        total+=boost;mass+=boost*alpha
        if j>=3:continue
        a=color[matte].astype('f')
        tex=resize(extend(color,matte),(w,h)).astype('f')
        # Match visible color moments, then mix in donor detail. Lighting is local to each subject.
        scale=np.clip((dev+8)/(a.std(0)+8),.58,1.6)
        tex=(tex-a.mean(0))*scale+mean
        z=(alpha*.94+.06)*boost*(1.7 if j==0 else 1.)
        weight+=z;surface+=tex*z[:,:,None]
    new=surface/np.maximum(.001,weight[:,:,None])
    # A broad vote supplies the missing matter. Weak support needs a local bridge.
    p=mass/total
    mask=(p>=.53)|((p>=.26)&closing(visible))
    mask=mask&unknown
    # Only additions attached to the visible object are eligible.
    _,cc=cv.connectedComponents((mask|visible).astype('uint8'))
    linked=np.zeros(int(cc.max())+1,bool);linked[cc[visible]]=True
    mask&=linked[cc]
    # Low frequencies continue the anchor. High frequencies come from the donor mixture.
    sigma=max(.9,min(w,h)*.054)
    low=cv.GaussianBlur(new,(0,0),sigma)
    near=cv.GaussianBlur(preview.astype('f'),(0,0),sigma)
    fill=new+.67*(near-low)
    return mask,np.clip(fill,0,255).astype('uint8'),np.clip(new,0,255).astype('uint8')

def observe(layer,labels):
    x,y,w,h=layer['rect'];H,W=labels.shape
    crop=labels[y:y+h,x:x+w]
    seen=crop==layer['region']
    # Omitted annotations may have masked part of this subject. Never overwrite a retained layer.
    missing=(crop!=0)&~np.isin(crop,layer['retained'])
    left,top,right,bottom=[round(.26*d) if edge and border.mean()>=.08 else 0 for edge,border,d in (
        (x<=1,seen[:,0],w),(y<=1,seen[0],h),(x+w>=W-1,seen[:,-1],w),(y+h>=H-1,seen[-1],h))]
    pad=((top,bottom),(left,right))
    return np.pad(seen,pad),np.pad(missing,pad,constant_values=True),pad

def attach(p,method):
    if method=='cutwork':return
    from paint import raw
    from shape_bank import shapes
    exclude=set(p['sources'])|{s['id'] for s in p['backdrop']['sources']}
    if p['layout']:exclude.add(p['layout']['source'])
    for t in p['layers']:
        t['retained']=[l['region'] for l in p['layers'] if l['source']==t['source']]
        labels=raw(p,t['source'])[1]
        v,u,pad=observe(t,labels)
        t['unknown']=int(u.sum())
        t['padding']=[list(part) for part in pad]
        if not u.any() and method not in ('blend','weave'):continue
        if method!='close':t['neighbors']=shapes().nearest(t['kind'],v,u,exclude)

def recover(t,source,ordinary,p):
    if not t.get('unknown') and p['method'] not in ('blend','weave'):return ordinary
    visible,unknown,pad=observe(t,source[1])
    rgb,a,x,y=ordinary;h,w=a.shape
    # Work at the source resolution, preserving the original renderer for known pixels.
    u,v,b,d=t['rect']
    chip=source[0][v:v+d,u:u+b]
    src=np.pad(chip,(*pad,(0,0)))
    nearest=extend(src,visible)
    m=p['method']
    if m=='close':alpha=closing(visible)&unknown;color=nearest
    else:
        alpha,color,weave=vote(src,visible,unknown,t.get('neighbors',[]),p)
        if m=='vote':color=nearest
    t['added']=int(alpha.sum())
    if not alpha.any() and m not in ('blend','weave'):return ordinary
    (top,bottom),(left,right)=pad
    strips=[round(top*h/d),round(bottom*h/d),round(left*w/b),round(right*w/b)]
    T,B,L,R=strips;size=(w+L+R,h+T+B)
    if m in ('blend','weave'):
        mix=.36 if m=='blend' else 1.
        color=weave
        aux=resize(weave[top:top+d,left:left+b],(w,h))
        rgb=cv.addWeighted(rgb,1-mix,aux,mix,0.)
    under=resize(color,size)
    cover=resize(alpha.astype('f'),size)
    region=np.s_[T:T+h,L:L+w]
    known=a[:,:,None]
    under[region]=np.where((cover[region]<.001)[:,:,None],rgb,
        np.clip(known*rgb+(1-known)*under[region],0,255).astype('uint8'))
    cover[region]=np.maximum(cover[region],a)
    return under,cover,x-L,y-T
