"""Rank training skeletons by caption evidence and learned verb likelihoods."""
from functools import lru_cache
import numpy as np,re
from gesture import atlas,bounds
from plan import features,read
from drape import library
from learn import NAMES

# Inflections are normalized here. No action is assigned a pose, angle or limb.
FORMS={}
for line in ('sitting sit sits sat seated seat','standing stand stands stood upright','walking walk walks walked',
             'riding ride rides rode rider','jumping jump jumps jumped leaping leaps','running run runs ran',
             'swinging swing swings swung','throwing throw throws threw','catching catches catch',
             'hitting hit hits','kicking kicks kick','holding holds hold held','carrying carry carries',
             'skiing ski skis skier','skateboarding skateboarder','surfing surfer','laying lies lying',
             'flying fly flies','kneeling kneels kneel','playing play plays','bending bends bent',
             'reaching reach reaches','dancing dances dance','crouching crouched squat squatting'):
    ws=line.split()
    for w in ws:FORMS[w]=ws[0]

@lru_cache(1)
def lexicon():
    with np.load('verbs.npz',allow_pickle=False) as z:
        return {v:i for i,v in enumerate(z['words'].tolist())},z['coef'],z['bins'],read('lexicon')
def verbs(text):
    index,_,_,table=lexicon()
    actions=[]
    for w in re.findall('[a-z]+',text.lower()):
        v=FORMS.get(w,w if w.endswith('ing') else '')
        if v not in index or v in actions or table[v]['information']<.017:continue
        actions.append(v)
    return sorted(actions,key=lambda v:-table[v]['information'])[:3]

def draw_pose(text,actions,objects,blocked,seed,shuffle):
    a=atlas()
    index,coef,bins,table=lexicon()
    n=len(bins)
    assert len(a.poses)==n
    rng=np.random.default_rng(seed+81219)
    score=a.quality.copy()+.44*rng.gumbel(size=n)
    for term in sum(features(text),[]):
        if term in a.terms and term not in actions:
            ids,weight=a.terms[term]
            score[ids.astype(int)]+=.34*weight*min(a.idf[term],4)
    for c in objects:
        if c in a.objects:
            ids,w=a.objects[c]
            score[ids.astype(int)]+=1.12+1.55*w
    signal=np.zeros(n)
    trace=[]
    for j,v in enumerate(actions):
        t=table[v];gain=(t['information']/(t['information']+.04))**.5/(1+j*.45)
        evidence=coef[index[v]][np.arange(len(NAMES)),bins].clip(-1.7,1.7).sum(1)
        ids,weight=a.terms[v]
        evidence[ids.astype(int)]+=4*weight
        signal+=gain*evidence
        trace.append(dict(word=v,examples=t['n'],feature=t['feature'],weight=round(gain,5)))
    if shuffle:signal=signal[np.random.default_rng(813892).permutation(n)]
    score+=signal
    for i,p in enumerate(a.poses):
        if p[0] in blocked:score[i]=-np.inf
    top=np.argsort(-score,kind='stable')[:64]
    i=int(top[0]);first=a.poses[i]
    props=[c for c in objects if c in first[4]]
    key=min(props,key=lambda c:first[4][c][0]) if props else None
    dist=np.mean((a.xy[top[1:]]-a.xy[i])**2,axis=(1,2))
    j=int(top[1+dist.argmin()])
    mix=.18 if dist.min()<.14 else .035
    second=a.poses[j]
    xy=(1-mix)*a.xy[i]+mix*a.xy[j]
    constraint=None
    if key:
        h=first[4][key]
        constraint=dict(kind=key,endpoint=h[1],relative=h[2:],distance=h[0])
    for v in trace:
        k=NAMES.index(v['feature'])
        v['selected_decile']=int(bins[i,k])+1
    return xy,dict(images=[first[0],second[0]],mix=mix,matches=sorted(set(sum(features(text),[]))&first[3].keys()),
          constraint=constraint,action=dict(terms=trace,signal=round(float(signal[i]),4),shuffle=shuffle))

def pose(p,shuffle):
    actions=verbs(p['text'])
    if not actions:return
    layers=p['layers'];objects=list(dict.fromkeys(l['kind'] for l in layers if 'figure' not in l))
    blocked={i for l in layers for i in l['images']}
    changed=[]
    for j,q in enumerate(layers):
        if 'figure' not in q:continue
        xy,r=draw_pose(p['text'],actions,objects,blocked,p['seed']+13227*j,shuffle)
        blocked.update(r['images'])
        lo,hi=bounds(xy)
        s=1024*q['extent']/max(hi-lo)
        center=1024*np.array([q['x'],q['y']])
        r.update(xy=((xy-(hi+lo)*.5)*s+center).round(6).tolist(),scale=float(s),
            palette=q['figure']['palette'],face=1 if xy[0,0]>=xy[1:3,0].mean() else -1,style80='atelier')
        q['figure']=r
        changed.append(j)
    for j in changed:
        r=layers[j]['figure']
        r['patterns']=library().retrieve(np.array(r['xy']),blocked)
    if changed:p['changes81']['actors']=changed
