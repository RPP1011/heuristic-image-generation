"""Synthesize a caption-specific landscape and compose existing foreground programs."""
from gesture import Gesture
from field import fields
from paintfield import INK,DEFAULT
import numpy as np

METHODS=['gesture','random','single','fusion','vista']

class Vista(Gesture):
    def __init__(self,mode='vista'):
        if mode not in METHODS:raise ValueError(mode)
        super().__init__('gesture')
        self.variant=mode
        if mode!='gesture':fields()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['variant']=self.variant
        if self.variant=='gesture':return p
        f=fields()
        avoid={i for l in p['layers'] for i in l['images']+l.get('figure',{}).get('images',[])}
        r=f.select('' if self.variant=='random' else text,seed,avoid)
        # Adaptive policy retains the original setting for weakly grounded captions.
        if self.variant=='vista':
            if not r['explicit'] and r['strength']<1.0:return p
            if not any(l['word'] for l in p['layers']):
                p['layers']=[]
                p.pop('operator',None)
        if self.variant=='single':r['weights']=[1.,0.,0.]
        grid=f.fuse(r)
        r['grid']=grid.tolist()
        r['labels']={str(i):f.names[i] for i in np.unique(grid)}
        r['materials']={k:INK.get(w.split('-')[0],DEFAULT) for k,w in r['labels'].items()}
        p['field']=r
        return p
