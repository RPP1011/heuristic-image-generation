"""Choose the back-to-front order with the least relative occlusion, with positions fixed."""
from itertools import permutations
import numpy as np
from gesture import prop_layer

def arrange_depth(lib,p):
    layers=p['layers'];n=len(layers)
    if not 2<=n<=6 or any('figure' in q for q in layers):return False
    canvas=np.zeros((1024,1024),np.uint8)
    for i,q in enumerate(layers):
        _,m,x,y=prop_layer(lib,q)
        h,w=m.shape
        l=max(0,x);t=max(0,y);r=min(1024,x+w);b=min(1024,y+h)
        if l>=r or t>=b:return False
        canvas[t:b,l:r]|=(m[t-y:b-y,l-x:r-x]>.5).astype(np.uint8)<<i
    # For each distinct set of overlapping layers, only its front layer survives.
    counts=np.bincount(canvas.ravel(),minlength=2**n)
    sets=np.arange(len(counts))
    regions=(sets[:,None]&(1<<np.arange(n)))!=0
    sizes=counts@regions
    if not sizes.min():return False
    def loss(order):
        covered=0;hidden=[0.]*n
        for i in reversed(order):
            hidden[i]=round(float(counts[regions[:,i]&((sets&covered)>0)].sum()/sizes[i]),6)
            covered|=1<<i
        return hidden
    start=tuple(p.get('operator',{}).get('order',range(n)))
    def cost(order):
        gaps=loss(order)
        return max(gaps)+.3*sum(g*g for g in gaps)
    end=min(permutations(start),key=cost)
    p['depth']=dict(start=list(start),end=list(end),before=loss(start),after=loss(end))
    if start!=end:p['operator']={**p.get('operator',{}),'order':list(end)}
    return start!=end
