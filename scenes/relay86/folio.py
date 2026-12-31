"""Joint scene retrieval and typed object slots. No foreground pixels from the scene template."""
import numpy as np
from functools import lru_cache
from plan import read
from ground import Ground,canonical,aspect
from stage84 import Stage
from select84 import index,preferred,vocab
from framing import move
from pigment import style
METHODS=['ground','stage','cast','region','fitted','folio']

@lru_cache(1)
def joint():
    db=index()
    return db,read('joints')
def excluded(p):
    src=set()
    for l in p['layers']:
        src.update(l['images']);f=l.get('figure',{})
        src.update(f.get('images',[]));src.update(t['image'] for t in f.get('patterns',[]))
    return src
def select(p):
    db,info=joint()
    ls=p['layers'];kinds=[canonical(l['kind']) for l in ls]
    terms=vocab(p['text'])
    cue=sorted(preferred(p['text'])&db.mass.keys())
    words=np.zeros(db.n);stuff=np.zeros(db.n);presence=np.zeros(db.n)
    for word in terms:
        if word in db.inv:
            j,a=db.inv[word]
            words[j]+=np.clip(np.log(db.n/(2+len(j))),.6,3.7)*a
    for k in cue:stuff+=np.minimum(1,np.sqrt(4*db.mass[k]))
    for k in sorted(set(kinds)):
        if k in db.people:presence+=np.where(db.people[k]>0,1+db.people[k],0)
    def norm(x):return x/max(1,x.max())
    prior=3.8*norm(words)+5.4*norm(stuff)+4.7*norm(presence)+1.8*db.quality
    rng=np.random.default_rng(854971+p['seed'])
    prior+=rng.gumbel(size=db.n)*.46
    prior[np.isin(db.ids,list(excluded(p)))]=-np.inf
    old=np.array([[l['x'],l['y'],l['extent']] for l in ls]).reshape(-1,3)
    ratios=[aspect(l) if 'fusion' in l else .45 for l in ls]
    def evaluate(i,flip):
        r=db.rows[i]
        available=info[str(r['id'])]
        # One-to-one class matches, trading off shape and distance to the proposed location.
        candidates=[]
        for j,l in enumerate(ls):
            for n,a in enumerate(available):
                if a['kind']!=kinds[j]:continue
                x,y,w,h=a['box']
                if flip:x=1-x
                err=abs(np.log((w/h)/ratios[j]))
                d=np.linalg.norm([x-old[j,0],y-old[j,1]])
                gain=1.5+2.5*min(.42,np.sqrt(a['area']))-.36*err-.94*d
                candidates.append((gain,j,n))
        used=set();matches={};value=0.
        for gain,j,n in sorted(candidates,reverse=True):
            if j in matches or n in used or gain<=0:continue
            value+=gain;matches[j]=n;used.add(n)
        value-=1.6*sum(a['area'] for n,a in enumerate(available) if n not in used)
        return float(prior[i]+value),matches
    options=[]
    for i in np.argsort(-prior)[:32]:
        for flip in [False,True]:
            score,pairs=evaluate(i,flip)
            options.append((score,int(i),flip,pairs))
    options.sort(key=lambda r:-r[0])
    score,i,flip,pairs=options[0]
    a=db.rows[i]
    slots=[dict(layer=j,instance=n,**info[str(a['id'])][n]) for j,n in sorted(pairs.items())]
    agreement=np.zeros(db.n)
    for k,m in a['area'].items():agreement+=np.sqrt(m*db.mass[k.split('-')[0]])
    fallback=prior+4*agreement+2*db.quality+rng.gumbel(size=db.n)*.28
    fallback[i]=-np.inf
    b=db.rows[int(np.argmax(fallback))]
    def record(q,rev):
        return dict(id=q['id'],cut=q['cut'],coverage=q['coverage'],area=q['area'],
            flip=rev,matched=sorted(set(q['words'])&set(terms)))
    return dict(joint=True,seed=p['seed']+857084,sources=[record(a,flip),record(b,bool(rng.integers(2)))],
        cues=cue,slots=slots,score=round(score,5),lit=False,horizon=a['cut'],
        parts=[round(float(z[i]),5) for z in (words,stuff,presence)],offset=round(float(rng.uniform(-.044,.044)),5))

def arrange(p):
    v=p['backdrop'];ls=p['layers']
    z=np.array([[l['x'],l['y'],l['extent']] for l in ls]).reshape(-1,3)
    if not v['slots']:return
    a=v['sources'][0];flip=a['flip']
    # Preserve support relations and joint limb targets as a connected group.
    rigid=bool(p['changes81'].get('edge') or p['binding']['action']!='unchanged' or
        p.get('proposal',{}).get('bindings') or any('partner' in l.get('figure',{}) for l in ls))
    after=z.copy();target=[]
    for s in v['slots']:
        j=s['layer']
        x,y,w,h=s['box']
        if flip:x=1-x
        x=(x-.5-v['offset'])/.97+.5
        new=max(w/.97,h)
        scale=float(np.clip(new/z[j,2],.60,1.58))
        size=np.clip(z[j,2]*(.22+.78*scale),.08,.9)
        ratio=aspect(ls[j]) if 'fusion' in ls[j] else .45
        foot=y+.5*h
        point=np.array([x,foot-.5*size*min(1,1/ratio),size])
        after[j]=.16*z[j]+.84*point
        target.append(j)
    if rigid:
        j=max(target,key=lambda j:z[j,2])
        scale=after[j,2]/z[j,2]
        after[:,:2]=after[j,:2]+scale*(z[:,:2]-z[j,:2])
        after[:,2]=scale*z[:,2]
        lo=(after[:,:2]-after[:,2:]/2).min(0);hi=(after[:,:2]+after[:,2:]/2).max(0)
        fit=min(1,.97/max(hi-lo))
        center=(hi+lo)/2;half=(hi-lo)*fit/2
        after[:,:2]=(after[:,:2]-center)*fit+np.clip(center,.01+half,.99-half)
        after[:,2]*=fit
    else:
        for j,l in enumerate(ls):
            d=after[j,2]
            r=aspect(l) if 'fusion' in l else .55
            half=np.minimum(1,[r,1/r])*d*.51
            after[j,:2]=np.clip(after[j,:2],half,1-half)
        # Reduce overlap of unrelated subjects without changing their order.
        for _ in range(3):
            for j in range(len(ls)):
                for k in range(j):
                    diff=after[j,:2]-after[k,:2]
                    d=np.linalg.norm(diff)
                    gap=.32*(after[j,2]+after[k,2])-d
                    if gap>0:
                        u=diff/max(d,.001) if d>.001 else np.array([1.,0.])
                        for t,sign in [(j,1),(k,-1)]:
                            m=.33*after[t,2]
                            after[t,:2]=np.clip(after[t,:2]+sign*.41*gap*u,m,1-m)
    v['fit']=dict(before=z.tolist(),after=after.round(6).tolist(),rigid=rigid)
    for l,q in zip(ls,v['fit']['after']):move(l,q)
def illuminate(p):
    v=p['backdrop'];v['lit']=True
    for s in v['slots']:
        l=p['layers'][s['layer']]
        q={k:s[k] for k in ['color','spread','surround','slope']}
        if v['sources'][0]['flip']:q['slope']*=-1
        l.get('figure',l)['light85']=q

class Folio(Ground):
    def __init__(self,m='folio'):
        super().__init__('ground')
        self.mode=m
        if m not in METHODS[2:]:raise ValueError(m)
        if m!='cast':joint()
    def filter_additions(self,text,named,add):
        keep=super().filter_additions(text,named,add)
        if named:
            self.note['suppressed']=keep
            return []
        return keep[:1]
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['mode85']=self.mode
        if self.mode!='cast':
            p['backdrop']=select(p)
            if self.mode in ('fitted','folio'):arrange(p)
            if self.mode=='folio':illuminate(p)
        return p
    def render(self,p):return style(super().render(p),p)
def engine(m):
    if m in ('ground','stage'):return Stage(m)
    return Folio(m)
