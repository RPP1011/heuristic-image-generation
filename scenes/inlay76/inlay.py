"""Staging and multi-view appearance controls."""
from glaze import *
from pieces import compile_object,decode
METHODS=["joint","glaze","align","catalog","blocks","inlay","cross"]

@lru_cache(1)
def images():return zipfile.ZipFile('sources76.zip')
@lru_cache(120)
def original(label,view):
    if view=='fluent':return swatch(label)
    raw=images().read(index()[label]['id']+'-'+view+'.png')
    return cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_UNCHANGED)

def surface76(q):
    if 'program' not in q:return surface(q)
    op=q['program'];name=q['material']
    im=original(name,op['first']) if op.get('catalog') else decode(op)
    rgb=im[:,:,:3].astype('f')
    alpha=im[:,:,3].astype('f')/255
    if q['tone']:
        color=np.array(list(bytes.fromhex(RGB[q['tone']]))[::-1],'f')
        lum=cv.cvtColor(rgb,cv.COLOR_BGR2GRAY)
        shade=lum-np.median(lum[alpha>.5])
        w=(.93-.66*np.clip((57-lum)/46,0,1))[:,:,None]
        rgb=rgb*(1-w)+(color+shade[:,:,None]*.52)*w
    if q['gain']:
        delta=np.zeros_like(rgb)
        mask=alpha>0
        delta[mask]=predict(features(im)[mask],model(index()[name]['group']))
        rgb+=q['gain']*cv.GaussianBlur(delta,(0,0),1.15)
    # Smooth random displacement with bounded control point offsets.
    uv=np.indices((N,N),dtype='f')[::-1].transpose(1,2,0)
    field=cv.resize(np.array(q['control'],'f'),(N,N),interpolation=cv.INTER_CUBIC)
    sample=lambda x:cv.remap(x,uv+field,None,cv.INTER_LINEAR)
    pic=sample(np.clip(rgb,0,255)*alpha[:,:,None]);mask=sample(alpha)
    y,x=np.where(mask>.15)
    sl=np.s_[max(0,y.min()-1):y.max()+2,max(0,x.min()-1):x.max()+2]
    mask=mask[sl];pic=pic[sl]
    if q['mirror']:mask=mask[:,::-1];pic=pic[:,::-1]
    h,w=mask.shape
    d=1024*q['extent']/max(h,w)
    shape=(max(1,round(w*d)),max(1,round(h*d)))
    mask=np.clip(cv.resize(mask,shape,interpolation=cv.INTER_CUBIC),0,1)
    pic=cv.resize(pic,shape,interpolation=cv.INTER_CUBIC)
    pic=np.clip(pic/np.maximum(.01,mask[:,:,None]),0,255)
    return pic,mask,round(1024*q['x']-shape[0]/2),round(1024*q['y']-shape[1]/2)

def compose76(p,lib):
    if not p.get('active'):return draw(lib,p)
    bg,ink=paint(p)
    for q in p['layers']:
        if 'material' in q:
            pic,m,x,y=surface76(q)
            q['alpha71']=hashlib.sha256(m.tobytes()).hexdigest()
        else:pic,m,x,y=prop_layer(lib,q)
        h,w=m.shape
        shadow=bg.copy()
        cv.ellipse(shadow,(round(x+w/2),y+h+6),(max(6,round(w*.42)),max(3,round(h*.037))),0,0,360,ink,-1,cv.LINE_AA)
        bg=cv.addWeighted(shadow,.21,bg,.79,0)
        layer(bg,pic,m,x,y)
    return finish(bg,p['seed'])


class Inlay(Glaze):
    def __init__(self,method='inlay'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('joint' if method=='joint' else 'glaze')
        self.method76=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        mode=p['method76']=self.method76
        if mode in ('joint','glaze') or not p.get('active'):return p
        # An explicit relation overrides the generic grid for exactly two layers.
        direction=re.search(r'\b(left|right|top|bottom) of\b',text,re.I)
        if len(p['layers'])==2 and direction:
            d=p['direction']=direction[1].lower()
            sign=-1 if d in ('left','top') else 1
            for j,q in enumerate(p['layers']):
                primary=.5+sign*(1-2*j)*.233
                cross=.5+np.clip(q['y']-.526,-.024,.024)
                q['x'],q['y']=[float(t) for t in ((primary,cross) if d in ('left','right') else (cross,primary))]
        for j,q in enumerate(p['layers']):
            if 'material' not in q or mode=='align':continue
            op=compile_object(q['material'],mode,seed+7601+103*j)
            if mode=='catalog':op['catalog']=True
            q['program']=op
        return p
    def render(self,p):return compose76(p,self.lib)
