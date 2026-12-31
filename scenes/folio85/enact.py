"""Compose learned posture likelihoods with explicit two-object layout constraints."""
import re
import numpy as np
from tailor import Tailor
from motion import pose
from framing import move
from motif import terms

METHODS=['atelier','scramble','pose','layout','enact']
# Each direction specifies an axis and the sign of the first subject relative to the second.
DIRECTIONS={'left of':(0,-1),'right of':(0,1),'above':(1,-1),'below':(1,1),
    'under':(1,1),'underneath':(1,1),'on top of':(1,-1),'beneath':(1,1),
    'next to':(0,0),'alongside':(0,0),'beside':(0,0)}
def locate(e,p):
    def mentions(t):
        words,_=terms(e.lib.planner,e.rewrite(t)[0])
        return [w['name'] for w in words if w['word']]
    layers=p['layers']
    for m in re.finditer(r'\b('+'|'.join(DIRECTIONS)+r')\b',p['text'].lower()):
        left,right=mentions(p['text'][:m.start()]),mentions(p['text'][m.end():])
        if not left or not right or left[-1]==right[0]:continue
        ids=[[i for i,l in enumerate(layers) if l['kind']==name] for name in (left[-1],right[0])]
        if any(len(z)!=1 for z in ids):continue
        a,b=(z[0] for z in ids)
        axis,sign=DIRECTIONS[m.group()]
        pair=[layers[a],layers[b]]
        old=np.array([[q['x'],q['y'],q['extent']] for q in pair])
        if not sign:sign=-1 if old[0,0]<=old[1,0] else 1
        sizes=old[:,2].copy()
        # Bound the scale change, then allocate two disjoint intervals within the canvas.
        sizes=np.maximum(sizes,.31*sizes.max())
        sizes*=min(.88/sizes.sum(),1.28)
        gap=.018 if m.group()=='on top of' else .048
        start=(1-gap-sizes.sum())*.5
        first=0 if sign<0 else 1
        pos=np.zeros((2,3));pos[:,2]=sizes
        pos[first,axis]=start+sizes[first]/2
        pos[1-first,axis]=1-start-sizes[1-first]/2
        if axis==0:
            base=.53+.5*sizes.max()
            pos[:,1]=base-sizes*.5
        else:pos[:,0]=.5+np.clip(old[:,0]-.5,-.044,.044)
        for q,where in zip(pair,pos):
            move(q,where)
            if 'figure' in q:
                q['figure'].pop('ik',None)
                q['figure'].pop('partner',None)
        p['changes81']['edge']=dict(a=a,b=b,relation=m.group(),axis=axis,sign=int(sign),
            before=old.round(6).tolist(),after=pos.round(6).tolist())
        return

class Enact(Tailor):
    def __init__(self,method='enact'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('atelier')
        self.method81=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        m=p['method81']=self.method81
        p['changes81']={}
        if m in ('scramble','pose','enact') and any('figure' in l for l in p['layers']):
            pose(p,m=='scramble')
        if m in ('layout','enact'):locate(self,p)
        return p

def engine(m):return Enact(m)
