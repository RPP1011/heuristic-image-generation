"""Transfer all matched objects from a captioned training scene as one unit."""
from functools import lru_cache
from collections import Counter
import numpy as np, json,cv2 as cv
from fit import tokens
from alloy import Alloy
from framing import geometry,move,stamp
METHODS=['joint','labels','caption','consensus','tableau','medoid']

class Library:
    def __init__(self):
        with np.load('scenes.npz',allow_pickle=False) as d:
            self.slots=d['slots'];self.ids=d['id']
            self.types={c:int(i) for i,c in json.loads(str(d['labels'])).items()}
            self.vocab={w:i for i,w in enumerate(d['vocab'])}
            self.ptr=d['ptr'];self.post=d['post'];self.freq=d['freq']
        self.lookup={}
    def instances(self,name):
        if name not in self.lookup:
            self.lookup[name]=(self.slots[:,:,0]==self.types[name]).sum(1,dtype=np.int16)
        return self.lookup[name]
    @lru_cache(512)
    def retrieve(self,names,text):
        # Exact set coverage dominates text. Empty text is the category control.
        active=Counter(w for w in names if w in self.types)
        if sum(active.values())<2:return []
        count=sum(np.minimum(n,self.instances(w)) for w,n in active.items())
        best=int(count.max())
        if best<2:return []
        pool=np.flatnonzero(count==best)
        n=len(count)
        weights=np.zeros(n)
        cues={}
        for word in sorted(tokens(text)):
            if word not in self.vocab:continue
            j=self.vocab[word]
            l,h=self.ptr[j:j+2]
            cue=np.log(n/(h-l))
            ids=self.post[l:h]
            weights[ids]+=cue*np.sqrt(self.freq[l:h].astype(float))
            cues[word]=ids
        a=self.slots[pool]
        # Reward large, intelligible subjects, penalize extra actors.
        score=weights[pool].copy()
        score-=.27*(np.count_nonzero(a[:,:,0],axis=1)-best)
        for w,k in active.items():
            mask=a[:,:,0]==self.types[w]
            score+=(np.log(.06+a[:,:,3]/255.)*(mask & (mask.cumsum(1)<=k))).sum(1)
        order=np.argsort(-score,kind='stable')[:12]
        terms={int(i):[] for i in pool[order]}
        for word,posting in cues.items():
            for i in np.intersect1d(posting,pool[order],assume_unique=True):terms[int(i)].append(word)
        result=[]
        for h in order:
            i=int(pool[h])
            slots=self.slots[i]
            pairs=[];used=set()
            for j,w in enumerate(names):
                if w not in self.types:continue
                for k in np.flatnonzero(slots[:,0]==self.types[w]):
                    if k not in used:
                        pairs.append((j,int(k)));used.add(k);break
            result.append(dict(source=int(self.ids[i]),terms=terms[i],score=round(float(score[h]),5),
                mapping=pairs,boxes=[(slots[k,1:].astype(float)/255.).tolist() for _,k in pairs]))
        return result

@lru_cache(1)
def library():return Library()

def project(row,base):
    out=base.copy()
    matched=[i for i,_ in row['mapping']]
    xy=np.array(row['boxes'])[:,:3]
    if np.sum((base[matched,0]-base[matched,0].mean())*(xy[:,0]-xy[:,0].mean()))<0:
        xy[:,0]=1-xy[:,0]
    # Preserve relative distances when reframing the exemplar for a square canvas.
    lo=(xy[:,:2]-xy[:,2:]/2).min(0);hi=(xy[:,:2]+xy[:,2:]/2).max(0)
    scale=.93/max(hi-lo)
    xy[:,:2]=.5+(xy[:,:2]-(hi+lo)/2)*scale
    xy[:,2]=np.clip(xy[:,2]*scale,.11,.92)
    out[matched]=xy
    return out

def visibility(lib,p):
    masks=[stamp(lib,q) for q in p['layers']]
    actors=['figure' in q for q in p['layers']]
    def measure(v):
        order=list(range(len(v)))
        if any(actors):order.sort(key=lambda i:1 if actors[i] else 0 if v[i,2]>=.32 else 2)
        elif 'operator' in p:order=p['operator']['order']
        seen=np.zeros((160,160),'uint8')
        hidden=np.zeros(len(v));area=np.zeros(len(v))
        for i in reversed(order):
            x,y,d=v[i]
            s=160*d/112
            m=cv.warpAffine(masks[i],np.array([[s,0,160*x-s*80],[0,s,160*y-s*80]]),(160,160),flags=cv.INTER_NEAREST)
            shown=cv.countNonZero(m&(1-seen))
            area[i]=shown/25600
            hidden[i]=max(0,1-shown/max(1,cv.countNonZero(masks[i])*s*s))
            seen|=m
        return area,hidden
    return measure

def choose(lib,p,method):
    layers=p['layers'];old=geometry(p)
    if len(old)<2:return
    rows=library().retrieve(tuple(q['kind'] for q in layers),'' if method=='labels' else p['text'])
    if not rows:return
    candidates=np.stack([project(r,old) for r in rows])
    first=int(np.random.default_rng(p['seed']+781).integers(min(3,len(rows))))
    subset=[i for i,r in enumerate(rows) if [q[0] for q in r['mapping']]==[q[0] for q in rows[first]['mapping']]]
    median=np.median(candidates[subset[:7]],axis=0)
    measure=visibility(lib,p)
    def metrics(v):
        a,h=measure(v)
        return dict(visible=a.round(6).tolist(),hidden=h.round(5).tolist())
    trace=p['layout']=dict(neighbors=rows,chosen=first,before=metrics(old),method=method)
    out=candidates[first]
    if method=='consensus':
        out=.3*out+.7*median
    if method=='medoid':
        from triads import relative,residual
        group=subset[:7]
        phi={i:relative(np.array(rows[i]['boxes'])[:,:3]) for i in group}
        j=min(group,key=lambda i:sum(residual(phi[i],phi[k]).sum() for k in group))
        trace.update(chosen=j)
        out=candidates[j]
    if method=='tableau':
        # Select ONE whole arrangement. Compare to robust center, allow shared expansion.
        picks=[]
        for j in subset[:7]:
            for blend in (0.,.4):
                for spread in (1.,1.26):
                    v=(1-blend)*candidates[j]+blend*old
                    v[:,:2]=.5+spread*(v[:,:2]-.5)
                    v[:,2]=np.maximum(v[:,2],.58*old[:,2])
                    v[:,:2]=np.clip(v[:,:2],.43*v[:,2:],1-.43*v[:,2:])
                    a,h=measure(v)
                    cost=(8*np.mean(np.maximum(0,h-.12)**2)-.36*np.mean(np.log(.003+a))
                        +1.2*np.mean(np.square(v-median))+.14*np.mean(np.log(v[:,2]/old[:,2])**2)
                        +.03*(rows[0]['score']-rows[j]['score'])+.055*(j!=first))
                    picks.append((float(cost),j,blend,spread,v))
        cost,j,b,s,out=min(picks,key=lambda z:z[0])
        trace.update(chosen=j,blend=b,spread=s,cost=round(cost,5))
    for q,v in zip(layers,out.round(7)):move(q,v)
    trace.update(after=metrics(geometry(p)))

class Tableau(Alloy):
    def __init__(self,method='tableau'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('joint')
        self.method78=method
        if method!='joint':library()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method78']=self.method78
        if self.method78!='joint':choose(self.lib,p,self.method78)
        return p
def engine(m):return Tableau(m)
