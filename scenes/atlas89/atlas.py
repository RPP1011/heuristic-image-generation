"""Caption-only patches. No class lookup, instance masks or labeled layouts."""
import numpy as np,cv2 as cv,zipfile,base64
from functools import lru_cache
from learn import terms,K,N,D
cv.setNumThreads(1)
@lru_cache(1)
def bank():return zipfile.ZipFile('tiles.zip')
def tile(p,r):
    key=str(r['id'])+'.webp'
    b=base64.b64decode(p['tiles'][key]) if 'tiles' in p else bank().read(key)
    return cv.imdecode(np.frombuffer(b,np.uint8),1)
# For each role, an output rectangle and aligned candidate source windows in twelfths.
ROLES=[('core',(1,1,10,10)),('left',(0,1,4,10)),('right',(8,1,4,10)),
       ('sky',(0,0,12,4)),('ground',(0,8,12,4))]
class Atlas:
    def __init__(self):
        with np.load('vocab.npz',allow_pickle=False) as z:
            self.ids=z['ids'];self.lookup={k:j for j,k in enumerate(z['words'].tolist())}
            self.count=z['counts'];self.codes=z['codes'];self.lift=z['lift']
            # Coarse Lab estimates to favor compatible seams without reading the whole bank.
            self.colors=z['centers'][:,:3]*z['std'][:3]+z['avg'][:3]
            self.df=(self.count>0).sum(0)
        self.control=np.random.default_rng(890913).permutation(K)
    def plan(self,text,seed,mode):
        rng=np.random.default_rng(seed+89203)
        keywords=terms(text)
        known=[s for s in keywords if s in self.lookup]
        cols=[self.lookup[s] for s in known]
        weight=np.minimum(4.25,np.log((len(self.ids)+3)/(self.df[cols]+1)))**.88
        counts=self.count[:,cols]
        lex=((counts>0)*(.47+.53*np.minimum(counts/3,1)))@weight
        if mode=='visual':lex*=0
        lut=weight@self.lift[cols]
        if mode=='shuffled':lut=lut[self.control]
        if mode=='lexical':lut*=0
        grid=lut[self.codes]
        # Summed-area tables over the text compatibility of visual words.
        integ=np.pad(grid.cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
        chosen=[];rows=[]
        canvas=np.zeros((D,D,3),'f')
        filled=np.zeros((D,D),bool)
        for role,(x,y,w,h) in ROLES:
            opts=[]
            for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-2,0),(2,0),(0,-2),(0,2)]:
                a,b=x+dx,y+dy
                if min(a,b)<0 or a+w>D or b+h>D:continue
                s=(integ[:,b+h,a+w]-integ[:,b,a+w]-integ[:,b+h,a]+integ[:,b,a])/(w*h)
                s=(s-s.mean())/max(.06,s.std())
                vote=np.clip(s,-2,3.2)-.18*(abs(dx)+abs(dy))
                if chosen:
                    overlap=filled[y:y+h,x:x+w]
                    other=canvas[y:y+h,x:x+w][overlap]
                    candidate=self.colors[self.codes[:,b:b+h,a:a+w][:,overlap]]
                    delta=np.abs(other-candidate)
                    vote-=np.minimum(4.5,(delta.mean(1)@np.array([.025,.038,.038])))
                opts.append((a,b,s,vote))
            val=np.stack([o[-1] for o in opts],1)
            ai=val.argmax(1)
            raw=lex+val.max(1)*(.99 if role=='core' else .84)
            if chosen and mode!='visual':
                # Give another requested term a chance after a strong central match.
                remaining=(counts[chosen].max(0)==0)*weight
                raw+=.59*((counts>0)@remaining)
            score=raw+rng.gumbel(size=len(raw))*(.53 if role=='core' else .67)
            score[chosen]=-np.inf
            j=int(np.argmax(score));chosen.append(j)
            a,b,s,_=opts[ai[j]]
            canvas[y:y+h,x:x+w]=self.colors[self.codes[j,b:b+h,a:a+w]]
            filled[y:y+h,x:x+w]=True
            rows.append(dict(id=int(self.ids[j]),role=role,source=[a,b,w,h],dest=[x,y,w,h],
                matched=[] if mode=='visual' else [k for k,n in zip(known,counts[j]) if n],lexical=round(float(lex[j]),4),
                visual=round(float(s[j]),4),combined=round(float(raw[j]),4)))
        return dict(mode=mode,known=known,unseen=sorted(set(keywords)-set(known)),sources=rows)
@lru_cache(1)
def atlas():return Atlas()
def seam(cost):
    # Cheapest continuous cut with a penalty for horizontal steps.
    h,w=cost.shape
    back=np.empty((h,w),np.int8)
    curr=cost[0].copy()
    for i in range(1,h):
        t=np.pad(curr,1,constant_values=1e7)
        choices=np.stack([t[:-2]+.06,curr,t[2:]+.06])
        back[i]=choices.argmin(0).astype('i')-1
        curr=choices.min(0)+cost[i]
    col=np.empty(h,'i');col[-1]=curr.argmin()
    for i in range(h-1,0,-1):col[i-1]=col[i]+back[i,col[i]]
    return col
def quilt(p):
    # All windows come from different photos. The outer strips own the frame.
    out=np.zeros((N,N,3),'f');labels=np.zeros((N,N),np.uint8)
    for j,r in enumerate(p['atlas']['sources']):
        a,b,w,h=[v*16 for v in r['source']];x,y=[v*16 for v in r['dest'][:2]]
        im=tile(p,r)[b:b+h,a:a+w].astype('f')
        canvas=out[y:y+h,x:x+w]
        mask=labels[y:y+h,x:x+w]
        if j==0:canvas[:]=im;mask[:]=1;continue
        turn=j>=3;flip=j in (2,4)
        def orient(a):
            if turn:a=a.swapaxes(0,1)
            return a[:,::-1] if flip else a
        src=orient(im);dst=orient(canvas);ids=orient(mask)
        # Gently reconcile color where two strips overlap.
        delta=dst[:,24:49].mean((0,1))-src[:,24:49].mean((0,1))
        src=np.clip(src+.45*np.clip(delta,-60,60),0,255)
        distance=np.abs(src-dst).mean(2)/80.
        cost=cv.GaussianBlur(distance,(5,5),1)[:,26:48]
        path=seam(cost+.14*((np.arange(22)-10)/11)**2)+26
        edge=path[:,None]-np.arange(64)[None,:]
        opacity=cv.GaussianBlur((edge>=0).astype('f'),(0,0),1.85)
        dst[:]=dst+(src-dst)*opacity[:,:,None]
        ids[edge>=0]=j+1
    assert labels.min()>0
    shares=(np.bincount(labels.ravel())[1:]/labels.size).round(6).tolist()
    assert len(shares)==5 and max(shares)<.56
    return cv.resize(out,(240,240),interpolation=cv.INTER_CUBIC),labels,shares
