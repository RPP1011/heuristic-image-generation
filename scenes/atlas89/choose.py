"""Select connected foreground examples, layout observations and two other scenery donors."""
from functools import lru_cache
from collections import Counter,defaultdict
import numpy as np
from plan import read
from neighbors import corpus
from parse import parse,COLORS
from extract import words

SENSE={'beach':'sand sea','shore':'sand sea','ocean':'sea','coast':'sea sand','seaside':'sea sand',
       'lake':'water','river':'river water','pond':'water','snowy':'snow','ice':'snow','skiing':'snow',
       'park':'grass tree','meadow':'grass','forest':'tree','trees':'tree','woods':'tree',
       'mountains':'mountain','mountain':'mountain','hill':'hill grass','pasture':'grass','field':'grass',
       'street':'road building','city':'building road','downtown':'building road','buildings':'building',
       'sidewalk':'pavement road','skyline':'building sky','kitchen':'cabinet counter',
       'bedroom':'wall floor','bathroom':'wall tile','room':'floor wall','brick':'brick','court':'playingfield'}

class Database:
    def __init__(self):
        c=corpus()
        self.fg=read('pieces');self.bg=read('plates')
        self.fg_index=defaultdict(list)
        self.grid=np.load('space.npz',allow_pickle=False)['grid']
        self.kinds={s:k for k,s in c.labels.items()}
        self.labels=c.labels
        self.used={}
        self.df=Counter()
        self.df.update({w:int(c.cut[j+1]-c.cut[j]) for j,w in enumerate(c.words)})
        for j,row in enumerate(self.fg):
            for t in row['parts']:self.fg_index[t['kind']].append((j,t))
        self.back={r['id']:r for r in self.bg}
    def lexical(self,s):
        return {w:min(4.5,np.log((1+corpus().n)/(2+self.df[w]))**.75)*(1.36 if w.endswith('ing') else 1) for w in sorted(words(s))}
    @staticmethod
    def score(row,weights):
        return sum(v*(.44+.56*min(1.,row['words'][w]/3)) for w,v in weights.items() if w in row['words'])
    def choose(self,p,rng,filtering):
        query=p['query'];w=self.lexical(query['caption'])
        targets=query['targets']
        # One donor can fulfill several slots. A named separation or stacking rule requires separate layers.
        pending=list(range(len(targets)));layers=[None]*len(pending);sources=[]
        while pending:
            by=defaultdict(list)
            for j in pending:
                if not query['relation'] or j==pending[0]:by[targets[j]['kind']].append(j)
            options=defaultdict(list)
            for name,ids in by.items():
                for i,t in self.fg_index[name]:
                    r=self.fg[i]
                    if r['id'] in sources:continue
                    a=t['area']/np.prod(r['shape'])
                    size=np.sqrt(min(1,a/.17))
                    good=1.6*size+1.5*t['solid']-.85*t['cut']+.34*min(1.,t['area']/9000)
                    options[i].append((good,name,t))
            if not options:
                p['missed'].extend(pending);break
            candidates=[]
            for i,ts in options.items():
                r=self.fg[i];at=Counter();matches=[]
                for gain,name,t in sorted(ts,key=lambda v:-v[0]):
                    if at[name]>=len(by[name]):continue
                    j=by[name][at[name]];at[name]+=1
                    tone=targets[j]['tone']
                    if tone:gain-=.008*np.linalg.norm(np.subtract(t['mean'],COLORS[tone]))
                    matches.append((float(gain),j,t))
                score=2.3*(len(matches)-1)+sum(o[0] for o in matches)/len(matches)+1.08*self.score(r,w)
                # Prefer complete examples, especially for stand-alone nouns.
                if len(matches)==1:score-=.46*matches[0][2]['cut']
                if filtering:
                    used={t['idx'] for _,_,t in matches}
                    penalty=0.
                    for _,_,t in matches:
                        x,y,b,d=t['rect']
                        total=0.
                        for z in r['parts']:
                            if z['idx'] in used:continue
                            u,v,a,h=z['rect']
                            hit=max(0,min(x+b,u+a)-max(x,u))*max(0,min(y+d,v+h)-max(y,v))
                            total+=min(hit,z['area'])/(b*d)
                        density=t['area']/(b*d)
                        penalty+=1.95*t['cut']+2.8*(1-t['solid'])+3.8*min(.75,total)+1.8*max(0,.46-density)
                    score-=penalty/len(matches)
                    # Caption evidence is image-level. A pair from opposite ends of the image may be unrelated.
                    if len(matches)>1:
                        gaps=[]
                        for a,(_,_,t) in enumerate(matches):
                            x,y,b,d=t['rect']
                            near=[]
                            for j,(_,_,other) in enumerate(matches):
                                if j==a:continue
                                u,v,wid,h=other['rect']
                                overlap=max(0,min(x+b,u+wid)-max(x,u))*max(0,min(y+d,v+h)-max(y,v))
                                gap=np.hypot(max(0,x-u-wid,u-x-b),max(0,y-v-h,v-y-d))
                                near.append(min(.6,overlap/min(b*d,wid*h))-min(1.,gap/max(b,d)))
                            gaps.append(max(near))
                        score+=2.4*sum(gaps)/len(matches)
                    # Diminish the influence of a verb appearing in only one annotation.
                    score+=sum(1.5*(min(5,r['words'].get(k,0))/5)**2 for k in w if k.endswith('ing'))
                candidates.append((score,i,matches))
            v=np.asarray([a[0] for a in candidates])+rng.gumbel(size=len(candidates))*.56
            score,i,chosen=candidates[int(v.argmax())];r=self.fg[i]
            for gain,j,t in chosen:
                layers[j]=dict(**targets[j],source=r['id'],shape=r['shape'],region=t['idx'],rect=t['rect'],
                    group=len(sources),annotation=t['id'],area=t['area'],cut=t['cut'],solid=t['solid'],
                    quality=round(gain,4),score=round(float(score),4),matched=sorted(set(r['words'])&set(w)))
                pending.remove(j)
            sources.append(r['id'])
        p['layers']=[t for t in layers if t is not None]
        p['sources']=sources
    def background(self,p,rng):
        s=p['query']['caption'];w=self.lexical(s)
        cues=sorted({v for k in w for v in SENSE.get(k,k).split()})
        kinds={l['kind'] for l in p['layers']}
        ranks=[]
        for r in self.bg:
            if r['id'] in p['sources']:continue
            area=sum(v for k,v in r['area'].items() if any(t in cues for t in k.split('-')))
            tags={a[0] for a in r['actors']}
            score=self.score(r,w)+2.35*r['coverage']+4*np.sqrt(area)+.82*len(tags&kinds)
            ranks.append((score,r))
        values=np.array([q[0] for q in ranks])
        a=int((values+rng.gumbel(size=len(ranks))*.48).argmax());u=ranks[a][1]
        agreement=np.array([sum(np.sqrt(v*u['area'].get(k,0.)) for k,v in r['area'].items()) for _,r in ranks])
        second=values+4*agreement+rng.gumbel(size=len(ranks))*.45;second[a]=-np.inf
        def entry(j):
            score,t=ranks[j]
            return dict(id=t['id'],cut=t['cut'],flip=bool(rng.integers(2)),matched=sorted(set(w)&set(t['words'])),score=round(float(score),4))
        p['backdrop']=dict(seed=p['seed']+971,sources=[entry(a),entry(int(second.argmax()))],
            cues=cues,offset=round(float(rng.uniform(-.049,.049)),5),horizon=u['cut'])
    def template(self,p,rng):
        c=corpus();g=self.grid;ls=p['layers']
        if not ls:return
        need=Counter(self.kinds[l['kind']] for l in ls)
        covered=np.zeros(c.n);mass=np.zeros(c.n)
        for k,n in sorted(need.items()):
            if k not in self.used:
                matches=g[:,:,0]==k
                self.used[k]=(matches.sum(1).astype('uint8'),(np.maximum(g[:,:,3],g[:,:,4])*matches).max(1))
            count,size=self.used[k]
            covered+=np.minimum(n,count)
            mass+=size/255
        _,ids,sim=c.top(p['query']['caption'])
        score=4.1*covered+1.8*mass
        if len(ids):score[ids]+=3*sim/max(sim)
        score-=.19*((g[:,:,0]>0).sum(1)-covered)
        score[np.isin(c.ids,p['sources']+[v['id'] for v in p['backdrop']['sources']])]=-np.inf
        score[covered==0]=-np.inf
        if not np.isfinite(score).any():return
        j=int((score+.32*rng.gumbel(size=c.n)).argmax())
        used=set();slots=[]
        for k,l in enumerate(ls):
            for a,(t,*xywh) in enumerate(g[j]):
                if a not in used and t==self.kinds[l['kind']]:
                    slots.append(dict(layer=k,box=(np.array(xywh)/255.).round(6).tolist()))
                    used.add(a);break
        p['layout']=dict(source=int(c.ids[j]),score=round(float(score[j]),4),slots=slots)
    def plan(self,text,seed,filtering=True):
        p=dict(text=text,seed=seed,query=parse(text),missed=[],layout=None)
        self.choose(p,np.random.default_rng(seed+87018),filtering)
        self.background(p,np.random.default_rng(seed+87219))
        self.template(p,np.random.default_rng(seed+87712))
        return p
@lru_cache(1)
def database():return Database()
