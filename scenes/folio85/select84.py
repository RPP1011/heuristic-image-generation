"""Select masked training scenery by caption, background composition and foreground scale."""
from functools import lru_cache
from collections import defaultdict,Counter
from plan import read
from fit import tokens
from ground import canonical
from framing import move
import numpy as np,re
# Generic scene terms mapped to the segmentation vocabulary.
SENSE={'beach':'sand sea','shore':'sand sea','ocean':'sea','coast':'sea sand','seaside':'sea sand',
       'lake':'water','river':'river water','pond':'water','snowy':'snow','ice':'snow','skiing':'snow',
       'park':'grass tree','meadow':'grass','forest':'tree','trees':'tree','woods':'tree',
       'mountains':'mountain','mountain':'mountain','hill':'hill grass','pasture':'grass','field':'grass',
       'street':'road building','city':'building road','downtown':'building road','buildings':'building',
       'sidewalk':'pavement road','skyline':'building sky','kitchen':'cabinet counter',
       'bedroom':'wall floor','bathroom':'wall tile','room':'floor wall','brick':'brick','court':'playingfield'}
def vocab(s):
    return sorted(tokens(s))
def preferred(text):
    terms=sorted(set(re.findall('[a-z]+',text.lower())))
    return set(sum([SENSE.get(w,w).split() for w in terms],[]))
class Index:
    def __init__(self):
        self.rows=read('plates')
        self.n=n=len(self.rows)
        self.ids=np.array([r['id'] for r in self.rows])
        self.tok=defaultdict(list);self.mass=defaultdict(lambda:np.zeros(n))
        self.people=defaultdict(lambda:np.zeros(n))
        self.drift=np.random.default_rng(844003).permutation(n)
        self.quality=np.zeros(n)
        for j,r in enumerate(self.rows):
            self.quality[j]=r['quality']
            for w,c in r['words'].items():self.tok[w].append((j,min(2.,np.sqrt(c))))
            for k,a in r['area'].items():
                for t in k.split('-'):self.mass[t][j]+=a
            for k,x,y,s,a in r['actors']:self.people[k][j]=max(self.people[k][j],min(1.,np.sqrt(a*7)))
        self.inv={w:(np.array([j for j,_ in v]),np.array([a for _,a in v])) for w,v in self.tok.items()}
    def select(self,p,shuffle=False):
        text=p.get('override84',p['text'])
        terms=vocab(text)
        src=set()
        kinds=set()
        for l in p['layers']:
            kinds.add(canonical(l['kind']))
            src.update(l['images']);fig=l.get('figure',{})
            src.update(fig.get('images',[]));src.update(x['image'] for x in fig.get('patterns',[]))
        hero=sorted(kinds)
        rng=np.random.default_rng(841219+p['seed'])
        caption=np.zeros(self.n);things=caption.copy();scene=caption.copy()
        for w in terms:
            if w not in self.inv:continue
            j,a=self.inv[w]
            caption[j]+=np.clip(np.log(self.n/(2+len(j))),.6,3.7)*a
        cues=sorted(preferred(text)&self.mass.keys())
        if 'override84' in p:hero=[]
        for k in hero:
            if k in self.people:things+=self.people[k]
        for k in cues:scene+=np.minimum(1,np.sqrt(3.8*self.mass[k]))
        def scale(x):return x/max(1,x.max())
        score=3.1*scale(caption)+2.2*scale(things)+5.5*scale(scene)+1.1*self.quality
        choices=[]
        # Temperature is deliberately low. The seed changes among credible settings.
        allowed=~np.isin(self.ids,list(src))
        if shuffle:allowed&=allowed[self.drift]
        for draw in range(4):
            cost=score+(.40+.09*draw)*rng.gumbel(size=self.n)
            i=int(np.argmax(np.where(allowed,cost,-np.inf)))
            allowed[i]=False
            r=self.rows[self.drift[i] if shuffle else i]
            choices.append(dict(id=r['id'],cut=r['cut'],flip=bool(rng.integers(2)),
                area=r['area'],actors=r['actors'],coverage=r['coverage'],matched=sorted(set(r['words'])&set(terms)),
                score=[round(float(x[i]),4) for x in [caption,things,scene]],ranked_id=self.rows[i]['id']))
            # Reward a shared material distribution to encourage a common horizon.
            similar=np.zeros(self.n)
            for k,a in self.rows[i]['area'].items():similar+=np.sqrt(a*self.mass[k.split('-')[0]])
            score+=1.1*similar/(draw+1)
        cut=float(np.clip(np.average([r['cut'] for r in choices],weights=[4,2,1,1]),.25,.72))
        return dict(sources=choices,cues=cues,horizon=round(cut,4),seed=p['seed']+840121,shuffled=shuffle)
@lru_cache(1)
def index():return Index()
def arrange(p):
    v=p['backdrop'];ls=p['layers']
    if not ls or p['changes81'].get('edge') or p['binding']['action']!='unchanged':return
    points=np.array([[l[k] for k in ('x','y','extent')] for l in ls])
    kinds=[canonical(l['kind']) for l in ls]
    anchors=[]
    for j,r in enumerate(v['sources']):
        for name,x,y,d,a in r['actors']:
            if name not in kinds:continue
            if r['flip']:x=1-x
            cut=r['cut'];h=v['horizon']
            y=h*y/cut if y<cut else h+(1-h)*(y-cut)/(1-cut)
            anchors.append([x,y,d,np.sqrt(a)/(1+j)])
    if not anchors:return
    obs=np.array(anchors);x,y,d=np.average(obs[:,:3],0,weights=obs[:,3])
    lo=(points[:,:2]-points[:,2:]/2).min(0);hi=(points[:,:2]+points[:,2:]/2).max(0)
    center=(lo+hi)/2
    scale=float(np.clip(.60+.40*d/points[:,2].max(),.75,1.14))
    scale=min(scale,.98/max(.01,max(hi-lo)))
    target=np.array([.5+.53*(x-.5),y-scale*(hi[1]-lo[1])*.5])
    c=.23*center+.77*target
    half=(hi-lo)*scale*.5
    c=np.clip(c,.01+half,.99-half)
    result=points.copy();result[:,:2]=(points[:,:2]-center)*scale+c;result[:,2]*=scale
    for l,a in zip(ls,result.round(7)):move(l,a)
    v['placement']=dict(n=len(obs),center=[round(float(t),5) for t in [x,y,d]],scale=round(scale,6),old=points.tolist())
