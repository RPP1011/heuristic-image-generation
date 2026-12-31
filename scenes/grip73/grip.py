"""Translate a prop to a learned body landmark, optionally recomposing the pair."""
import numpy as np,cv2 as cv
from functools import lru_cache
from plan import read
from fit import features,ROLES
from alloy import Alloy
from gesture import prop_layer,figure
from framing import move
import copy

METHODS=['joint','wrist','opposite','transfer','grip','framed']
@lru_cache(1)
def rules():return read('rules')

def predict(text,kind,named):
    d=rules()
    drop={} if named else d['subtract'].get(kind,{})
    def counts(k):return np.array(d['all'].get(k,[0]*4))-drop.get(k,[0]*4)
    n=counts('*');prior=n/n.sum()
    votes=[]
    for term in features(text,kind):
        a=counts(term)
        if a.sum()<12:continue
        prob=(a+24*prior)/(a.sum()+24)
        lift=np.log(prob/prior)
        votes.append((float(lift.max()),term,lift))
    votes=sorted(votes,reverse=True)[:4]
    logit=.78*np.log(prior)
    for i,(_,term,v) in enumerate(votes):logit+=v/(1+.65*i)
    group=d['named'].get(kind,{}) if named else {}
    if group:
        a=np.array([group.get(r,[0])[0] for r in ROLES])
        logit+=1.45*np.log((a+18*prior)/(a.sum()+18)/prior)
    p=np.exp(logit-logit.max());p/=p.sum()
    idx=int(np.argmax(p));label=ROLES[idx]
    pool=d['pooled'].get(kind,d['pooled']['*']) if not named else d['pooled']['*']
    params={}
    for role in ROLES:
        global_row=pool[role]
        local=group.get(role,[0]*4)
        weight=local[0]/(local[0]+24)
        params[role]=((1-weight)*np.array(global_row[1:])+weight*np.array(local[1:])).round(5).tolist()
    return dict(role=label,confidence=round(float(p[idx]),5),posterior=p.round(5).tolist(),
        terms=[dict(word=w,effect=v.round(3).tolist()) for _,w,v in votes],
        source='named' if named else 'transfer',removed=int(sum(d['all']['*'])-n.sum()),params=params)

def points(r):
    xy=np.array(r['xy'])
    return dict(hand=xy[5:7],foot=xy[11:13],seat=xy[7:9].mean(0,keepdims=True))

def snapshot(layers):
    return [{k:copy.deepcopy(q[k]) for k in ('x','y','extent','quarter') if k in q} |
        ({'joints':copy.deepcopy(q['figure']['xy']),'scale':q['figure']['scale']} if 'figure' in q else {}) for q in layers]

def restore(p):
    g=p.get('grip')
    if not g:return
    for q,u in zip(p['layers'],g['rest']):
        for k in ('x','y','extent'):q[k]=u[k]
        if 'quarter' in u:q['quarter']=u['quarter']
        else:q.pop('quarter',None)
        if 'figure' in q:q['figure'].update(xy=u['joints'],scale=u['scale'])
    p.pop('grip')

def fit_canvas(layers):
    lo=np.array([1.,1.]);hi=np.array([0.,0.])
    for q in layers:
        if 'figure' in q:
            r=q['figure'];xy=np.array(r['xy'])/1024
            a=xy.min(0)-.29*r['scale']/1024
            b=xy.max(0)+.29*r['scale']/1024
        else:
            a=np.array([q['x'],q['y']])-.53*q['extent']
            b=a+1.06*q['extent']
        lo=np.minimum(lo,a);hi=np.maximum(hi,b)
    s=np.clip(.92/max(.1,max(hi-lo)),.32,1.85)
    for q in layers:
        pt=.5+s*(np.array([q['x'],q['y']])-.5*(lo+hi))
        move(q,[*pt,s*q['extent']])

def place(lib,p,actor,obj,role,params,framed=False,side=None,bias=0.):
    layers=p['layers'];q=layers[obj];a=layers[actor];r=a['figure']
    pts=points(r)[role]
    x,y,size=params
    if framed:
        # Blend measured and generated ratios in log space. Bound extreme shrinkage.
        extent=np.clip(r['scale']*size/1024,.14,.79)
        q['extent']=round(float(np.exp(.38*np.log(q['extent'])+.62*np.log(extent))),6)
        if role=='foot':
            _,m,_,_=prop_layer(lib,q)
            vs,us=np.where(m>.5)
            if np.ptp(vs)>1.1*np.ptp(us):q['quarter']=not q.get('quarter',False)
    _,m,left,top=prop_layer(lib,q)
    v,u=np.where(m>.5)
    if not len(v):raise ValueError('Empty contact surface')
    old=np.array([q['x'],q['y']])*1024
    target=np.column_stack([u+left,v+top])
    # Snap the learned position on the bounding box to an actual occupied pixel.
    width=max(1,np.ptp(u));height=max(1,np.ptp(v))
    best=None
    for j,point in enumerate(pts):
        if side is not None and side!=j:continue
        for sign in [-1,1]:
            sx=np.clip(.5+sign*x+bias,.01,.99)
            sy=np.clip(.5+y,.01,.99)
            err=((u-u.min())/width-sx)**2+((v-v.min())/height-sy)**2
            i=int(np.argmin(err))
            delta=point-target[i]
            low=target.min(0)+delta;high=target.max(0)+delta
            clip=np.maximum(10-low,0)+np.maximum(high-1014,0)
            crowd=np.linalg.norm((old+delta)-np.array(r['xy'])[1:3].mean(0))
            cost=np.linalg.norm(delta)+2*clip.sum()+.8*max(0,.75*r['scale']-crowd)
            if best is None or cost<best[0]:best=(cost,j,delta,sign,target[i],point)
    if best is None:raise ValueError('Unavailable limb')
    _,j,delta,sign,anchor,tip=best
    q['x'],q['y']=map(float,(old+delta)/1024)
    if framed:fit_canvas(layers)
    return dict(side=j,sign=sign,bias=bias,delta=delta.round(4).tolist(),anchor=anchor.tolist(),tip=tip.round(4).tolist())

def apply(lib,p,m,forced=None,actor=None,obj=None,side=None,bias=0.):
    restore(p)
    if m=='joint' and not forced:return
    layers=p['layers']
    ix=[i for i,q in enumerate(layers) if 'figure' in q]
    if not ix:return
    candidates=[]
    for j,q in enumerate(layers):
        if 'figure' in q or obj is not None and j!=obj:continue
        d=predict(p['text'],q['kind'],m in ('grip','framed'))
        for i in ix:
            if actor is not None and actor!=i:continue
            val=max(d['posterior'][:3])-.45*d['posterior'][3]-.045*abs(i-j)+.08*bool(q.get('word'))
            candidates.append((val,i,j,d))
    if not candidates:return
    _,i,j,d=max(candidates,key=lambda x:x[0])
    role=forced or d['role']
    if role=='apart':return
    if not forced:
        if m=='opposite':role='foot' if role=='hand' else 'hand'
        if m=='wrist':role='hand'
    params=d['params'][role]
    rest=snapshot(layers)
    shift=place(lib,p,i,j,role,params,m=='framed',side,bias)
    p['grip']=dict(actor=i,object=j,role=role,decision=d,rest=rest,**shift)

class Grip(Alloy):
    def __init__(self,m='grip'):
        if m not in METHODS:raise ValueError(m)
        super().__init__('joint')
        self.m=m
        if m!='joint':rules()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method73']=self.m
        apply(self.lib,p,self.m)
        return p
