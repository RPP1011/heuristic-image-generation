"""Bind mentions to instances and separate the surface that supports an object from its contents."""
from consensus import Consensus
from plan import read
from framing import move
from functools import lru_cache
import numpy as np,re
METHODS=['consensus','resolve','clean','place','ground']
@lru_cache(None)
def data(key):return read(key)
def canonical(kind):return data('links').get(kind,{}).get('target',kind)
def rate(k):return data('hosts').get(canonical(k),{}).get('rate',0.)
def relation(text):return bool(re.search(r'\b(on|in|inside|atop|topped|contains?|holding|filled)\b',text,re.I))
def aspect(l):
    f=l['fusion']['shape']
    return np.clip(np.exp(np.dot([f,1-f],np.log(l['source_ratios']))),.09,11.)
def compose(p):
    layers=p['layers'];trace=p['binding']
    if not layers or any('figure' in q for q in layers) or p['changes81'].get('edge'):return
    old=[[q[k] for k in ('x','y','extent')] for q in layers]
    text=p['text']
    if len(layers)==2 and layers[0]['kind']==layers[1]['kind'] and re.search(r'\b(two|both|pair|2|side by side)\b',text,re.I):
        for i,q in enumerate(layers):
            d=float(min(.77,.433/min(1.,aspect(q))))
            move(q,[.263+.474*i,.52,d])
        trace.update(action='separate',old=old)
        return
    if len(layers)<2 or len(layers)>6 or not relation(text):return
    if re.search(r'\b(next to|beside|behind|near|alongside|in front)\b',text,re.I):return
    ids=[i for i,q in enumerate(layers) if rate(q['kind'])>=.5]
    if not ids:return
    i=max(ids,key=lambda i:rate(layers[i]['kind']))
    q=layers[i];key=canonical(q['kind'])
    if sum(canonical(v['kind'])==key for v in layers)>1:return
    rest=[j for j in range(len(layers)) if j!=i]
    guests=[canonical(layers[j]['kind']) for j in rest]
    hosts=data('hosts')
    r=aspect(q)
    d=.91;w=d*min(1,r);h=d*min(1,1/r)
    move(q,[.5,.54,d])
    q['turn']=0.
    trace.update(action='support',old=old,host=i,links=[])
    # A two-row grid for multiple supported objects. For a single object use the learned center.
    n=len(rest)
    for t,j in enumerate(rest):
        lookup=key+'|'+guests[t]
        stat=hosts.get(lookup,hosts[key])
        x,y,s=stat['mean']
        if n==1:
            u=.5+w*np.clip(x-.5,-.15,.15)
            v=.54+h*np.clip(y-.5,-.27,.13)
            size=d*np.clip(s*1.12,.33,.55)
        else:
            cols=(n+1)//2 if n>=4 else n
            col=t%cols;row=t//cols
            u=.5+w*.80*((col+.5)/min(cols,n-row*cols)-.5)
            v=.54+h*((row-.5)*.38 if n>=4 else -.07)
            size=max(.14,min(.36,w*.75/cols,h*(.34 if n>=4 else .63)))
        move(layers[j],[u,v,size])
        trace['links'].append(dict(guest=j,key=lookup if lookup in hosts else key,n=stat['n'],median=stat['mean']))
    p.setdefault('operator',{})['order']=[i]+rest

class Ground(Consensus):
    def __init__(self,method='ground'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('consensus')
        self.variant=method
        if method in ('resolve','place','ground'):data('links');data('hosts')
        if method in ('clean','ground'):data('ownership');data('hosts')
    def filter_additions(self,text,named,add):
        if self.variant not in ('resolve','place','ground'):return add
        general={canonical(k) for k in named}
        reject=[k for k in add if k in general]
        closed=bool(named and (re.search(r'\b(empty|only|alone|single|just)\b',text,re.I) or
            re.match(r'^\s*(?:one|two|1|2)\b',text,re.I) or
            (len(named)>1 and relation(text) and any(rate(k)>=.5 for k in named))))
        keep=[c for c in add if c not in reject and not closed]
        self.note.update(aliases={k:canonical(k) for k in named if k!=canonical(k)},blocked=reject,
            other=[c for c in add if c not in reject and c not in keep],closed=closed)
        return keep
    def plan(self,text,seed):
        self.note=dict(action='unchanged',mended=[])
        p=super().plan(text,seed)
        p.update(method83=self.variant,binding=self.note)
        if self.variant in ('clean','ground'):
            table=data('ownership')
            for j,l in enumerate(p['layers']):
                if 'figure' in l:continue
                recipes=[]
                for k in l['donors']:
                    r=table.get(str(k))
                    recipes.append(dict(r,complete=rate(l['kind'])>=.5) if r and (r['inside']>=.045 or rate(l['kind'])>=.5) else None)
                if any(recipes):
                    l['mend']=recipes
                    self.note['mended'].append([j,[None if not r else [r['coverage'],r['labels']] for r in recipes]])
        if self.variant in ('place','ground'):compose(p)
        return p
def engine(method):return Ground(method)
