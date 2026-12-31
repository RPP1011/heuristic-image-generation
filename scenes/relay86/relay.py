"""Transfer a learned person / object configuration to independently produced layers."""
from functools import lru_cache
import numpy as np
from folio import Folio,canonical,excluded
from ground import Ground
from neighbors import corpus
from fit import tokens
from drape import library
from framing import move
from contact86 import orient,pin
METHODS=['ground','folio','pose','paired','aligned','relay']

class Bank:
    def __init__(self):
        c=corpus()
        with np.load('actions.npz',allow_pickle=False) as z:
            self.keys=z['keys'];self.x=z['geom'];self.bits=z['masks']
        self.kinds={v:np.flatnonzero(self.keys[:,3]==k) for k,v in c.labels.items()}
        self.img=np.searchsorted(c.ids,self.keys[:,0])
        assert np.array_equal(c.ids[self.img],self.keys[:,0])
    def relevance(self,text):
        c=corpus()
        terms=sorted(tokens(text)&c.index.keys())
        rel=np.zeros(c.n)
        for t in terms:
            j=c.index[t];a,b=c.cut[j:j+2]
            boost=1.65 if t.endswith('ing') else .85
            rel[c.rows[a:b]]+=boost*c.weight[a:b]*min(5.,c.idf[j])**.65
        return rel*c.norm,terms
    def pick(self,actor,prop,rank,blocked,rng):
        name=canonical(prop['kind'])
        if name not in self.kinds:return
        pool=self.kinds[name]
        pool=pool[~np.isin(self.keys[pool,0],list(blocked))]
        if not len(pool):return
        z=self.x[pool]
        dist=z[:,32:].min(1)
        words=rank[self.img[pool]]
        # Do not prescribe a limb for any category. Infer the joint distribution from observations.
        size=np.abs(np.log(z[:,29]/np.clip(prop['extent']/actor['extent'],.1,2.)))
        radius=np.linalg.norm(z[:,27:29],axis=1)
        gain=1.35*words+1.15*np.exp(-dist/.084)-.42*size-.23*radius
        gain+=rng.gumbel(size=len(pool))*.42
        j=int(np.argmax(gain))
        return float(gain[j]),int(pool[j])
@lru_cache(1)
def bank():return Bank()

def observed_pose(l,xy,u,ids,terms,blocked):
    r=l['figure']
    c=corpus();i=np.searchsorted(c.ids,ids[0])
    words=set(c.words[t] for t in c.post[c.ptr[i]:c.ptr[i+1]])
    size=l['extent']*1024
    center=np.array([l['x'],l['y']])*1024
    pts=xy*size+center
    r.update(xy=pts.round(6).tolist(),scale=float(u*size),images=[ids[0]],mix=0.,
        matches=sorted(words&set(terms)),face=1 if xy[0,0]>=xy[1:3,0].mean() else -1,
        patterns=library().retrieve(pts,blocked),constraint=None)
    for key in ['partner','ik','action']:r.pop(key,None)

def locate(l,q,delta,ratio,pair_count):
    a=np.array([l['x'],l['y']]);b=np.array([q['x'],q['y']])
    # Joint scale. Keep small objects large enough for a readable painting.
    r=np.clip(ratio,.12,2.1)
    centers=np.stack([np.zeros(2),delta])
    lo=np.min(centers-np.array([[.53],[r*.5]]),0)
    hi=np.max(centers+np.array([[.53],[r*.5]]),0)
    limit=.92/max(hi-lo)
    preferred=.62*l['extent']+.38*min(1.22,q['extent']/r)
    d=min(limit,max(.52 if pair_count==1 else .30,preferred))
    mid=(hi+lo)/2
    half=d*(hi-lo)/2
    w=np.clip(l['extent']/(q['extent']+l['extent']),.28,.72)
    base=w*a+(1-w)*b
    center=np.clip(base,.02+half,.98-half)
    points=center+(centers-mid)*d
    move(l,[*points[0],d]);move(q,[*points[1],d*r])

def apply(lib,p,method):
    ls=p['layers']
    people=[j for j,q in enumerate(ls) if 'figure' in q]
    props=[j for j,q in enumerate(ls) if 'figure' not in q]
    p['links86']=[]
    # Retain explicit ordering constraints already enforced upstream.
    if not people or not props or p['changes81'].get('edge'):return
    store=bank();rng=np.random.default_rng(p['seed']+860122)
    rel,terms=store.relevance(p['text'])
    avoid=excluded(p)|{s['id'] for s in p['backdrop']['sources']}
    pairs=[]
    for i in sorted(people,key=lambda j:-ls[j]['extent']):
        candidates=[]
        for j in props:
            opt=store.pick(ls[i],ls[j],rel,avoid,rng)
            if not opt:continue
            score,row=opt
            score-=.66*np.hypot(ls[i]['x']-ls[j]['x'],ls[i]['y']-ls[j]['y'])
            candidates.append((score,row,j))
        if not candidates:break
        score,row,j=max(candidates)
        avoid.add(int(store.keys[row,0]));props.remove(j)
        pairs.append((i,j,row,score))
    for i,j,row,score in pairs:
        l,q=ls[i],ls[j];z=store.x[row].astype(float);ids=store.keys[row].tolist()
        xy=z[:26].reshape(13,2);u=z[26];offset=z[27:29];size=z[29]
        obs=dict(actor=i,prop=j,source=ids[:3],category=canonical(q['kind']),row=row,score=round(score,5),
            delta=offset.round(6).tolist(),ratio=round(float(size),6),distance=z[32:].round(5).tolist(),
            initial=[[item[k] for k in ('x','y','extent')] for item in (l,q)])
        # Mirror the entire observation to maintain the original left-to-right staging.
        target=np.unpackbits(store.bits[row]).reshape(32,32).astype('f')
        if (q['x']-l['x'])*offset[0]<0:
            xy[:,0]*=-1;offset[0]*=-1;target=target[:,::-1].copy()
            obs['mirror']=True
        observed_pose(l,xy,u,ids,terms,avoid)
        if method!='pose':locate(l,q,offset,size,len(pairs))
        if method in ('aligned','relay'):obs['overlap']=orient(lib,q,target)
        if method=='relay':obs['pin']=pin(lib,l,q,z[32:])
        p['links86'].append(obs)

class Relay(Folio):
    def __init__(self,method='relay'):
        super().__init__('folio')
        if method not in METHODS[2:]:raise ValueError(method)
        self.variant86=method
        bank()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method86']=self.variant86
        apply(self.lib,p,self.variant86)
        return p

def engine(m):
    if m=='ground':return Ground('ground')
    if m=='folio':return Folio('folio')
    return Relay(m)
