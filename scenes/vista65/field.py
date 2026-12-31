"""Select and fuse caption-indexed region fields. No pixel crops or image embeddings."""
import numpy as np,json,zipfile,cv2 as cv
from collections import defaultdict
from functools import lru_cache
from words import terms
class Fields:
    def __init__(self):
        with zipfile.ZipFile('fields.zip') as z:
            b=json.loads(z.read('bank.json'))
            self.maps=np.frombuffer(z.read('maps.u8'),np.uint8).reshape(-1,40,40)
        self.names={int(i):w for i,w in b['labels'].items()}
        self.lift=b['lift']
        self.ids=np.array([i for i,_ in b['rows']])
        self.area=np.stack([np.bincount(m.ravel(),minlength=256) for m in self.maps])/1600
        tok=defaultdict(list)
        for i,(_,ws) in enumerate(b['rows']):
            for w in ws:tok[w].append(i)
        self.tok={k:np.array(v) for k,v in tok.items()}
        self.idf={k:np.log(b['n']/n) for k,n in b['freq'].items()}
        self.direct=defaultdict(list)
        for i,w in self.names.items():
            if len(terms(w.split('-')[0]))==1:self.direct[next(iter(terms(w.split('-')[0])))].append(i)

    def select(self,text,seed,avoid):
        rng=np.random.default_rng(seed+6065)
        term=sorted(terms(text))
        extra=np.zeros(256);prior=np.zeros(256)
        score=np.zeros(len(self.maps))
        trace={}
        for w in term:
            if w in self.tok:score[self.tok[w]]+=min(3,.55*self.idf[w])
            if w in self.direct:extra[self.direct[w]]=8
            for c,v in self.lift.get(w,{}).items():prior[int(c)]+=v
            if w in self.lift or w in self.direct:
                trace[w]=dict(categories=self.direct.get(w,[]),links=self.lift.get(w,{}))
        weights=extra+prior
        score+=np.minimum(1,np.sqrt(self.area*2.25))@weights
        score[np.isin(self.ids,list(avoid))]=-np.inf
        # Anchor plus two independent frames with similar class proportions.
        score+=rng.gumbel(size=len(score))*.52
        i=int(np.argmax(score))
        score+=np.sqrt(self.area)@np.sqrt(self.area[i])*8
        score[i]=-np.inf
        a=[i,*np.argsort(-score)[:2].tolist()]
        return dict(images=self.ids[a].tolist(),rows=a,weights=[.52,.28,.20],
            mirror=rng.integers(2,size=3).tolist(),seed=seed,trace=trace,
            explicit=bool(extra.max()),strength=round(float(weights.max()),3))

    def fuse(self,p):
        rng=np.random.default_rng(p['seed']+14269)
        a=self.maps[p['rows']].copy()
        for j,m in enumerate(p['mirror']):
            if m:a[j]=a[j,:,::-1]
        # Use a shared coarse displacement, then independent perturbations.
        y,x=np.mgrid[:128,:128].astype(np.float32)
        def warp(sz,v):
            return cv.resize(rng.normal(0,v,(sz,sz,2)).astype('f'),(128,128),interpolation=cv.INTER_CUBIC)
        uv=(np.stack([x,y],2)+.5)*40/128-.5+warp(4,1.55)
        labels=np.unique(a);scores=np.zeros((len(labels),128,128),np.float32)
        for m,w in zip(a,p['weights']):
            coord=uv+warp(5,.72)
            for c in np.unique(m):
                v=cv.GaussianBlur((m==c).astype('f'),(0,0),1.05)
                scores[np.searchsorted(labels,c)]+=w*cv.remap(v,coord,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        return labels[scores.argmax(0)]

@lru_cache(1)
def fields():return Fields()
