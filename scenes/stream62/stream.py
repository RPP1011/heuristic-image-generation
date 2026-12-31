"""Continuous donor deformation, caption selection and grounded staging."""
from parts import *
from whole import whole
from plan import read,features
from flow import solve,deform,extend
from stage import render_scene

ARMS=('intact','donor','whole','fixed','stream','quality','selected','guided','stage')

def rank(bank,catalog,p,text):
    # Select one ordered pair before rendering. No evaluation or image search.
    views=bank.db[p['kind']]
    terms=set(sum(features(text),[]))
    rng=np.random.default_rng(p['grain_seed']+48711)
    best=None
    for i,view in enumerate(views):
        for l,r,flip,similarity in view['pairs']:
            for a,b in [(l,r),(r,l)]:
                sa,sb=(view['samples'][str(k)] for k in (a,b))
                cues=catalog['words'][str(sb['image'])]
                votes={t:cues[t] for t in sorted(terms) if t in cues}
                quality=catalog['quality'][str(b)]
                score=.32*similarity+quality+.25*(p['view']==i)+.42*sum(votes.values())+.38*rng.gumbel()
                if best is None or score>best[0]:
                    best=(score,dict(donors=[a,b],images=[sa['image'],sb['image']],reflect=flip,
                                source_ratios=[sa['ratio'],sb['ratio']],view=i,
                                evidence=dict(matches=votes,quality=quality,pair=similarity,score=round(score,6))))
    p.update(best[1])

def masks(lib,p):
    a,b=p['donors']
    t=paths(lib.get(a)['outline'])>0
    d=paths(lib.get(b)['outline'])>0
    if p['reflect']:d=d[:,::-1].copy()
    return t,d

def form(lib,p,method):
    t,d=masks(lib,p)
    y=artwork(lib,p['donors'][1],p['ink'])
    if p['reflect']:y=y[:,::-1].copy()
    if method in ('donor','selected','quality'):return y,d,0.
    fixed=method=='fixed'
    w=1. if fixed else float(p['strength'])
    pic,inside,_=deform(t,d,y,w,fixed)
    return pic,inside,w

def surface_stream(lib,p,method):
    if method=='whole':return whole(lib,p)
    if method=='intact':return compose(lib,p,'intact')
    a,b=p['donors']
    x,inside,w=form(lib,p,method)
    x=extend(x,inside)
    field=distance(inside)
    rng=np.random.default_rng(p['grain_seed'])
    fine,mid=np.sqrt((np.square(lib.get(a)['rms'])+np.square(lib.get(b)['rms']))*.5)
    grit=noise(rng)*min(12,fine*.72)
    soft=resize(rng.standard_normal((36,36),dtype=np.float32),N)
    fluct=grit+soft*min(5.,mid*.18)
    raw=x+(p['light']*relief(field)+p['grain']*fluct)[:,:,None]
    p['ratio']=float(np.exp(w*np.log(p['source_ratios'][0])+(1-w)*np.log(p['source_ratios'][1])))
    return np.clip(raw,0,255).astype('f'),inside.astype('f')

def paint_flow(lib,p,method):
    raw,mask=surface_stream(lib,p,method)
    if p.get('tone'):
        hue=color(COLORS[p['tone']])
        light=gray(raw)
        val=(light-np.mean(light[mask>.5]))[:,:,None]
        raw=.25*raw+.75*np.clip(hue+val*.95,0,255)
    size=1024*p['extent']
    r=np.clip(p['ratio'],.09,11.)
    w=max(10,int(size*min(1,r)));h=max(10,int(size*min(1,1/r)))
    if p['mirror']:raw=raw[:,::-1];mask=mask[:,::-1]
    margin=int(.13*size)+4
    data=cv.copyMakeBorder(cv.resize(rgbbyte(raw),(w,h),interpolation=cv.INTER_CUBIC),margin,margin,margin,margin,cv.BORDER_REPLICATE)
    matte=cv.copyMakeBorder(cv.resize(mask,(w,h)),margin,margin,margin,margin,cv.BORDER_CONSTANT)
    H,W=matte.shape
    matrix=cv.getRotationMatrix2D((W/2,H/2),p['turn'],1)
    return cv.warpAffine(data,matrix,(W,H)),cv.warpAffine(matte,matrix,(W,H))


def generate(lib,p):
    def painter(q):return paint_flow(lib,q,p['policy'])
    if p['policy']=='stage':return render_scene(p,painter)
    return render(None,p,p['policy'],paint_object=lambda db,q,ink,style:painter(q))

class Stream(Engine):
    def __init__(self,method='stream'):
        if method not in ARMS:raise ValueError(method)
        self.method=method
        self.old=reserved()
        self.terms=self.known=supplied()
        self.lib=Bank()
        if method in ('quality','selected','guided','stage'):self.catalog=read('catalog')
    def plan(self,text,seed):
        p=super().plan(text,seed)
        for q in p['layers']:
            if self.method in ('quality','selected','guided','stage'):
                rank(self.lib,self.catalog,q,text if self.method!='quality' else '')
            for unused in ('shape','surface','weights','slot','warp'):q.pop(unused,None)
            q.update(strength=.65,ink=1.)
        return p
    def render(self,p):return generate(self.lib,p)
