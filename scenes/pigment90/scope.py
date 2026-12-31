"""Separate appearance requests from geometry. Assign each to one mention."""
import re
from functools import lru_cache
from choose import database
from parse import parse,dictionary,COLORS
from pigments import HUES,MATERIALS,ALIASES
from plan import read
from arrange import arrange
from complete import attach
import numpy as np
@lru_cache(1)
def palette():return read('pigments')['terms']

def adjective(w):
    t=ALIASES.get(w,w)
    return t if t in HUES or t in MATERIALS else None

def phrase(s):
    tokens=s.split();mod=[]
    while len(tokens)>1 and adjective(tokens[0]):
        mod.append(adjective(tokens.pop(0)))
    return ' '.join(tokens),mod

def request(text):
    t=text.lower().strip().rstrip('.')
    # Two independent noun phrases can have unknown heads. Preserve their slots.
    m=re.fullmatch(r'(?:an? )?([a-z ]{3,44}?) (and|beside|next to|to the left of|to the right of) (?:an? )?([a-z ]{3,44})',t)
    if m:
        a,left=phrase(m[1]);b,right=phrase(m[3])
        if (left or right) and len(a.split())<=3 and len(b.split())<=3:
            q=parse(a+' beside '+b);q['targets']=[]
            q['relation']='right' if 'right' in m[2] else 'beside'
            for j,s in enumerate([a,b]):
                entry=parse(s)
                if entry['targets']:
                    subj=dict(entry['targets'][-1],tone=None,mention=j)
                    q['targets'].append(subj)
            return q,[left,right],[a,b]
    # General captions retain the original multi-object grammar.
    tokens=re.findall('[a-z]+|[1-5]',t)
    forms=dictionary();attrs=[];omitted=set();i=0;start=0
    while i<len(tokens):
        found=False
        for n in range(min(3,len(tokens)-i),0,-1):
            word=' '.join(tokens[i:i+n])
            if word not in forms:continue
            if word in ('orange','glass') and any(' '.join(tokens[i+n:i+n+h]) in forms for h in (1,2,3)):continue
            if word=='tie' and i and tokens[i-1]=='to':continue
            mods=[]
            for k in range(i-1,max(start-1,i-5,-1),-1):
                if tokens[k] in ('and','with','of','on','in','a','the','an','by','at'):break
                value=adjective(tokens[k])
                if value:
                    mods.insert(0,value);omitted.add(k)
            attrs.append(mods)
            i+=n;start=i;found=True;break
        if not found:i+=1
    q=parse(' '.join(t for j,t in enumerate(tokens) if j not in omitted))
    for v in q['targets']:v['tone']=None
    return q,attrs,[]

def solve(text,seed,m):
    db=database()
    if m=='infill':
        p=arrange(db.plan(text,seed),'infill');attach(p,'infill');return p
    query,attrs,heads=request(text)
    p=dict(text=text,seed=seed,query=query,missed=[],layout=None,attributes=attrs,heads=heads)
    db.choose(p,np.random.default_rng(seed+87018),True)
    db.background(p,np.random.default_rng(seed+87219))
    db.template(p,np.random.default_rng(seed+87712))
    p=arrange(p,m);attach(p,'infill')
    assign(p)
    return p
def assign(p):
    m=p['method'];terms=palette()
    seq=p['attributes'][::-1] if m=='reverse' else p['attributes']
    for j,l in enumerate(p['layers']):
        i=l['mention']
        words=seq[i] if i<len(seq) else []
        l['requested']=words
        op=dict(seed=p['seed']+9013+j*317,relief=m=='relief')
        for w in words:
            if m=='neutral':continue
            if m=='fixed':
                if w in COLORS:op['hue']=dict(name=w,bgr=COLORS[w])
                continue
            if w in terms:op['hue' if w in HUES else 'material']=dict(name=w,**terms[w])
        l['surface']=op
