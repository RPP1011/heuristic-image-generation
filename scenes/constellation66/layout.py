"""Compose compatible training layouts by aligning shared instances in a common frame."""
import numpy as np,re,json,zipfile,math
from functools import lru_cache
from plan import tokens
from gesture import bounds

class Layouts:
    def __init__(self):
        with zipfile.ZipFile('layouts.zip') as z:d=json.loads(z.read('layout.json'))
        self.rows=d['rows']
        self.codes={w:int(i) for i,w in d['names'].items()}
        self.idf={w:(i,v) for i,(w,v) in enumerate(d['vocab'])}
        self.counts=np.zeros((len(self.rows),max(self.codes.values())+1),np.int8)
        self.index={}
        self.words=[[] for w in self.idf]
        for j,(image,boxes,words) in enumerate(self.rows):
            self.index[image]=j
            for c,*_ in boxes:self.counts[j,c]+=1
            for u in words:self.words[u].append(j)
        self.words=[np.array(t,dtype=int) for t in self.words]
        self.tot=self.counts.sum(1)

    def solve(self,p,language):
        rng=np.random.default_rng(p['seed']+88193)
        layers=p['layers']
        if len(layers)<2 or re.search(r'\b(left of|right of|above|below|beneath|underneath|on top of)\b',p['text'],re.I):return
        codes=[self.codes.get(q['kind'],0) for q in layers]
        needed=np.bincount(codes,minlength=self.counts.shape[1])
        subset=np.flatnonzero(needed)
        match=np.minimum(needed[subset],self.counts[:,subset]).sum(1)
        if max(match)<2:return
        score=2.0*match-.23*np.minimum(7,self.tot-match)+.50*rng.gumbel(size=len(match))
        ws={t:self.idf[t] for t in sorted(set(tokens(p['text']))) if t in self.idf}
        if language:
            for t,(u,idf) in ws.items():score[self.words[u]]+=min(2.,idf*.46)
        used=set(p.get('field',{}).get('images',[]))
        for q in layers:
            used.update(q['images']);used.update(q.get('figure',{}).get('images',[]))
        for i in used:
            if i in self.index:score[self.index[i]]=-np.inf
        placed={};steps=[]
        for _ in range(len(layers)):
            covered=np.bincount([codes[i] for i in placed],minlength=len(needed))
            unseen=needed-covered
            if placed:
                gain=np.minimum(unseen[subset],self.counts[:,subset]).sum(1)
                link=(self.counts[:,covered>0]>0).any(1)
                ok=link & (gain>0) & (match>=2)
            else:
                gain=match
                ok=match>=2
            good=np.flatnonzero(ok & np.isfinite(score))
            if len(good)==0:break
            best=gain[good].max()
            pool=good[gain[good]==best]
            # A few candidates suffice for the subsequent aspect test.
            trial=pool[np.argsort(-score[pool])[:32]]
            winner=None
            for j in trial:
                image,boxes,words=self.rows[j]
                available=list(enumerate(boxes))
                taken={};cost=0.
                for l in list(placed)+[k for k in range(len(codes)) if k not in placed]:
                    q=layers[l]
                    if 'figure' in q:
                        lo,hi=bounds(np.array(q['figure']['xy'])/q['figure']['scale'])
                        w,h=hi-lo;ratio=w/h
                    else:
                        a,b=q['source_ratios'];ratio=a**.65*b**.35
                    def mismatch(pair):
                        _,(_,x,y,w,h)=pair
                        return abs(math.log(ratio*h/w))
                    opts=[entry for entry in available if entry[1][0]==codes[l]]
                    if not opts:continue
                    row=min(opts,key=lambda z:mismatch(z)*.42+.13*z[0])
                    available.remove(row);cost+=min(2.,mismatch(row))
                    _,(_,x,y,w,h)=row
                    taken[l]=np.array([float(x),float(y),float(max(w,h))])
                fresh=taken.keys()-placed.keys()
                if not fresh or (placed and not taken.keys()&placed.keys()):continue
                sizes=[v[2] for v in taken.values()]
                value=score[j]-.44*cost+.48*math.log(min(sizes)/max(sizes))
                if winner is None or value>winner[0]:winner=(value,int(j),taken)
            if winner is None:break
            value,j,taken=winner
            image,boxes,words=self.rows[j]
            anchor=next((k for k in taken if k in placed),None)
            if anchor is not None:
                # Similarity transfer about the common object. No source pixels.
                s=placed[anchor][2]/taken[anchor][2]
                delta=placed[anchor][:2]-s*taken[anchor][:2]
                for v in taken.values():
                    v*=s;v[:2]+=delta
            elif rng.integers(2):
                for v in taken.values():v[0]=512-v[0]
            ids=sorted(taken.keys()-placed.keys())
            for l in ids:placed[l]=taken[l]
            steps.append(dict(image=image,slots=ids,anchor=anchor,hits=[w for w,(u,_) in ws.items() if u in words],
                              pool=len(pool),value=round(float(value),5)))
            score[j]=-np.inf
            if len(placed)==len(layers):break
        if len(placed)<2:return
        # Use quantized source centers. Compress extreme size ratios smoothly.
        indices=sorted(placed)
        xy=np.stack([placed[l] for l in indices])
        xy[:,2]=xy[:,2].max()*(xy[:,2]/xy[:,2].max())**.78
        missing=[i for i in range(len(layers)) if i not in placed]
        raw=normalize(xy)
        if missing:
            # Leave room for disconnected subjects and preserve the inferred group.
            raw[:,:2]=(raw[:,:2]-.5)*.72+[.37,.5];raw[:,2]*=.72
        layout=np.zeros((len(codes),3));layout[indices]=raw
        for n,i in enumerate(missing):
            layout[i]=[.86,(n+.5)/len(missing),min(.21,.83/len(missing))]
        return dict(steps=steps,missing=missing,proposed=layout.round(7).tolist(),language=language)

def normalize(boxes):
    b=boxes.copy()
    lo=(b[:,:2]-b[:,2:]/2).min(0);hi=(b[:,:2]+b[:,2:]/2).max(0)
    s=.9/max(hi-lo)
    b[:,:2]=(b[:,:2]-(lo+hi)*.5)*s+[.5,.515]
    b[:,2]*=s
    return b

@lru_cache(1)
def layouts():return Layouts()
