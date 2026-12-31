"""Synthesize posed figures using caption-indexed keypoints and local limb constraints."""
import numpy as np,cv2 as cv,json,zipfile,re,math
from functools import lru_cache
from collections import defaultdict
from actor import figure,palette,unit
from space import Space
from scope import execute
from stream import paint_flow
from stage import layer
from scenery import paint,finish
from plan import features

ARMS=('space','idle','gesture','joint','reach')

class Atlas:
    def __init__(self):
        with zipfile.ZipFile('poses.zip') as z:data=json.loads(z.read('atlas.json'))
        self.poses=data['poses']
        self.xy=np.array([q[2] for q in self.poses])
        self.idf=data['idf']
        terms=defaultdict(list);objects=defaultdict(list)
        for i,(_,visible,_,words,props) in enumerate(self.poses):
            for t,n in words.items():terms[t].append((i,math.sqrt(n/5)))
            for k,r in props.items():objects[k].append((i,1/(1+r[0])))
        self.terms={k:np.array(t).T for k,t in terms.items()}
        self.objects={k:np.array(t).T for k,t in objects.items()}
        self.quality=np.array([q[1] for q in self.poses])*.08
    def select(self,text,prop,seed,blocked,idle):
        rng=np.random.default_rng(seed+86721)
        words=sum(features('person standing upright' if idle else text),[])
        scores=self.quality+.54*rng.gumbel(size=len(self.poses))
        for t in words:
            if t in self.terms:
                i,w=self.terms[t]
                scores[i.astype(int)]+=min(4.,self.idf[t])*w
        if idle:
            scores-=4*np.abs(self.xy[:,11:13,1].mean(1)-1.56)+np.abs(self.xy[:,0,0])*2
        elif prop in self.objects:
            i,w=self.objects[prop]
            scores[i.astype(int)]+=3.5+2*w
        for i,r in enumerate(self.poses):
            if r[0] in blocked:scores[i]=-np.inf
        top=np.argsort(-scores)[:96]
        i=int(top[0]);a=self.poses[i]
        key=prop if prop and prop in a[4] and not idle else None
        def cost(j):
            # Compare pose in the pelvis frame. Only blend compatible examples.
            x=np.mean((self.xy[j]-self.xy[i])**2)
            if key:
                b=self.poses[j][4].get(key)
                if not b:return 100+x
                x+=.12*np.mean(np.square(np.subtract(a[4][key][2:],b[2:])))
            return x
        j=int(min(top[1:],key=cost))
        b=self.poses[j]
        mix=round(float(rng.uniform(.14,.31)),4) if cost(j)<.45 else .07
        xy=self.xy[i]*(1-mix)+self.xy[j]*mix
        constraint=None
        if key:
            h=a[4][key];delta=np.array(h[2:])
            if key in b[4]:delta=delta*(1-mix)+mix*np.array(b[4][key][2:])
            constraint=dict(kind=key,endpoint=h[1],relative=delta.round(5).tolist(),distance=h[0])
        return xy,dict(images=[a[0],b[0]],mix=mix,matches=[t for t in words if t in a[3]],
                       constraint=constraint)

@lru_cache(maxsize=1)
def atlas():return Atlas()

def bounds(xy):
    return xy.min(0)-[.27,.32],xy.max(0)+[.30,.24]

def two_bone(a,b,c,target):
    # Preserve the measured segment lengths and choose the nearer elbow/knee branch.
    l,h=np.linalg.norm(b-a),np.linalg.norm(c-b)
    u=unit(target-a)
    if np.linalg.norm(u)<.9 or min(l,h)<1.:return b,c
    d=np.clip(np.linalg.norm(target-a),abs(l-h)+.01,l+h-.01)
    x=(l*l-h*h+d*d)/(2*d)
    offset=np.array([-u[1],u[0]])*math.sqrt(max(0,l*l-x*x))
    mid=a+x*u
    return min([mid+offset,mid-offset],key=lambda v:np.linalg.norm(v-b)),a+d*u

def prop_layer(lib,q):
    im,m=paint_flow(lib,q,'space')
    if q.get('quarter'):
        im=cv.rotate(im,cv.ROTATE_90_CLOCKWISE)
        m=cv.rotate(m,cv.ROTATE_90_CLOCKWISE)
    h,w=m.shape
    return im,m,round(q['x']*1024-w/2),round(q['y']*1024-h/2)

def adjust(r,strength):
    info=r.get('ik')
    if not info:raise ValueError('No reachable limb on this layer')
    xy=np.array(info['rest'])
    a,b,c=info['chain']
    if strength:
        target=(1-strength)*xy[c]+strength*np.array(info['target'])
        xy[b],xy[c]=two_bone(xy[a],xy[b],xy[c],target)
    info['strength']=float(strength)
    info['after']=round(float(np.linalg.norm(xy[c]-info['target'])),4)
    r['xy']=xy.round(5).tolist()

def fit_contact(lib,r,q,strength):
    endpoint=r['constraint']['endpoint']
    if endpoint>=4:return
    chain=([1,3,5],[2,4,6],[7,9,11],[8,10,12])[endpoint]
    tip=np.array(r['xy'][chain[-1]])
    _,mask,left,top=prop_layer(lib,q)
    iy,ix=np.where(mask>.5)
    if not len(ix):return
    points=np.stack([ix+left,iy+top],axis=1)
    ds=np.linalg.norm(points-tip,axis=1);j=int(ds.argmin())
    if ds[j]>r['scale']*.85:return
    r['ik']=dict(chain=chain,target=points[j].tolist(),rest=r['xy'],before=round(float(ds[j]),4))
    adjust(r,strength)

class Gesture(Space):
    def __init__(self,mode='reach'):
        if mode not in ARMS:raise ValueError(mode)
        super().__init__()
        self.arm=mode
        if mode!='space':atlas()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['arm']=self.arm
        if self.arm=='space':return p
        layers=p['layers']
        actors=[j for j,q in enumerate(layers) if q['kind']=='person' and q.get('word')]
        if not actors:return p
        avoid={n for q in layers for n in q['images']}
        choices=[(j,q) for j,q in enumerate(layers) if q['kind']!='person']
        eligible=[(j,q) for j,q in choices if q['kind'] in atlas().objects]
        prop=eligible[0][1]['kind'] if eligible else None
        for j in actors:
            q=layers[j]
            xy,r=atlas().select(text,prop,seed+13227*j,avoid,self.arm=='idle')
            avoid.update(r['images'])
            r['palette']=palette(seed+1921*j,text,q)
            r['face']=1 if xy[0,0]>=xy[1:3,0].mean() else -1
            lo,hi=bounds(xy)
            center=np.array([q['x'],q['y']])*1024
            unit_px=1024*q['extent']/max(hi-lo)
            origin=center-(lo+hi)*.5*unit_px
            # Use empirical transforms only on unambiguous two-object scenes.
            if self.arm in ('joint','reach') and r['constraint'] and len(layers)==2 and len(eligible)==1 and not re.search(r'\b(beside|next to|left of|right of|alongside)\b',text.lower()):
                idx,item=eligible[0]
                x,y,d=r['constraint']['relative']
                d=np.clip(d,.42,4.5)
                lo=np.minimum(lo,[x-d/2,y-d/2]);hi=np.maximum(hi,[x+d/2,y+d/2])
                unit_px=880/max(hi-lo)
                origin=np.array([512,524])-(lo+hi)*.5*unit_px
                item.update(x=round(float((origin[0]+unit_px*x)/1024),6),
                            y=round(float((origin[1]+unit_px*y)/1024),6),extent=round(float(d*unit_px/1024),6))
                r['partner']=idx
            r.update(scale=round(float(unit_px),5),xy=(origin+xy*unit_px).round(5).tolist())
            if 'partner' in r:
                fit_contact(self.lib,r,layers[r['partner']],float(self.arm=='reach'))
            q['figure']=r
        return p
    def render(self,p):return draw(self.lib,p)

def draw(lib,p):
    actors=[q for q in p['layers'] if 'figure' in q]
    if not actors:return execute(lib,p)
    bg,ink=paint(p)
    fg=[]
    for q in p['layers']:
        if 'figure' in q:continue
        im,mask,x,y=prop_layer(lib,q)
        fg.append((q,im,mask,x,y))
    if p['setting']!='sky':
        shadow=bg.copy()
        for q in actors:
            r=q['figure'];xy=np.array(r['xy'])
            f=xy[11:13].mean(0)
            cv.ellipse(shadow,(round(f[0]),round(xy[:,1].max()+r['scale']*.14)),
                       (round(r['scale']*.68),max(3,round(r['scale']*.055))),0,0,360,ink,-1,cv.LINE_AA)
        for q,im,m,x,y in fg:
            if q['extent']>.28:
                cv.ellipse(shadow,(round(q['x']*1024),round(y+np.where(m>.5)[0].max())),
                    (round(330*q['extent']),round(18*q['extent'])),0,0,360,ink,-1,cv.LINE_AA)
        bg=cv.addWeighted(shadow,.26,bg,.74,0)
    # Small held props in front, large surfaces behind the actor.
    for q,im,m,x,y in fg:
        if q['extent']>=.32:layer(bg,im,m,x,y)
    for q in actors:figure(bg,q['figure'])
    for q,im,m,x,y in fg:
        if q['extent']<.32:layer(bg,im,m,x,y)
    for q in actors:
        r=q['figure']
        if 'partner' in r and r['constraint']['endpoint']<2:
            figure(bg,r,r['constraint']['endpoint'])
    return finish(bg,p['seed'])