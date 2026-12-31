"""Use one caption neighborhood for subjects, pose selection and setting."""
import numpy as np,re
from alloy import Alloy
from motif import terms
from neighbors import corpus
from field import fields
from paintfield import INK,DEFAULT
from gesture import fit_contact,prop_layer
from framing import move

METHODS=['joint','shuffled','nouns','scene','context','coupled']

def additions(s,named,available,text):
    if re.search(r'\b(no|neither|without|not)\b',text.lower()):return []
    add=[]
    for r in s['classes']:
        c=r['name']
        if c not in available or c in named or not r['center']:continue
        threshold=(.53 if named else .40)+(.27 if c=='person' else 0.)
        if r['prob']+.38*r['size']>=threshold:add.append(c)
    return add[:max(0,min(2,5-len(named)))]

def environment(p,query,seed):
    f=fields()
    avoid={i for l in p['layers'] for i in l['images']+l.get('figure',{}).get('images',[])}
    r=f.select(query,seed,avoid)
    if not r['explicit'] and r['strength']<1.:return
    grid=f.fuse(r)
    r['grid']=grid.tolist()
    r['labels']={str(i):f.names[i] for i in np.unique(grid)}
    r['materials']={k:INK.get(w.split('-')[0],DEFAULT) for k,w in r['labels'].items()}
    p['field']=r

def couple(lib,p):
    # Use the contact endpoint learned with this pose. Limit motion to small props.
    if re.search(r'\b(beside|next to|left of|right of|alongside|behind|near)\b',p['text'].lower()):return
    used=set()
    for i,l in enumerate(p['layers']):
        r=l.get('figure')
        if not r or not r.get('constraint'):continue
        h=r['constraint'];end=h['endpoint']
        if end>=4:continue
        targets=[(j,q) for j,q in enumerate(p['layers']) if j not in used and q['kind']==h['kind'] and 'figure' not in q]
        if not targets:continue
        xy=np.array(r['xy'])
        tip=xy[[5,6,11,12][end]]
        def gap(q):return np.linalg.norm(np.array([q['x'],q['y']])*1024-tip)
        j,q=min(targets,key=lambda item:gap(item[1]))
        used.add(j)
        old=[q['x'],q['y'],q['extent']]
        _,mask,x,y=prop_layer(lib,q)
        yy,xx=np.where(mask>.5)
        if not len(xx):continue
        offset=tip-np.stack([xx+x,yy+y],axis=1)
        delta=offset[np.argmin((offset**2).sum(1))]/1024
        if q['extent']<=.7 and np.linalg.norm(delta)<.52:
            b=q['extent']*.37
            pos=np.clip(np.array(old[:2])+.92*delta,b,1-b)
            move(q,[*pos,old[2]])
        fit_contact(lib,r,q,1.)
        if 'ik' in r:r['partner']=j
        p['proposal'].setdefault('bindings',[]).append(dict(actor=i,prop=j,endpoint=end,old=old,
            gap=round(float(np.linalg.norm(delta)),5),ik='ik' in r))

class Context(Alloy):
    def __init__(self,method='context'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('joint')
        self.method79=method
        if method!='joint':corpus()
    def plan(self,text,seed):
        m=self.method79
        if m=='joint':return super().plan(text,seed)
        s=corpus().infer(text,m=='shuffled')
        query,_=self.rewrite(text)
        detected,_=terms(self.lib.planner,query)
        named=[r['name'] for r in detected if r['word']]
        add=additions(s,named,self.lib.db,text) if m!='scene' else []
        if hasattr(self,'filter_additions'):
            add=self.filter_additions(text,named,add)
        # Mark additions with an explicit singular count so counts cannot leak across slots.
        expanded=text+''.join('. one '+c for c in add)
        hint=' '.join([expanded,*s['cues'][:7]])
        self.action79=hint if m in ('shuffled','context','coupled') else text
        p=super().plan(expanded,seed)
        p['text']=text
        p['proposal']=dict(s,method=m,named=named,added=add,expanded=expanded)
        if m!='nouns':environment(p,hint,seed)
        if m=='coupled':couple(self.lib,p)
        return p
def engine(m):return Context(m)
