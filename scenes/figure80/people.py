"""Separate missing people from missing props, keeping both seeds of a prompt together."""
from plan import read,save
from manifest import METHODS
import numpy as np
from report import interval

def report():
    ps=read('natural')
    boxes=read('natural_boxes')
    ids=[i for i,p in enumerate(ps) if 'person' in p['pair']]
    assert ids==list(range(24,48))
    out={};det={}
    for m in METHODS:
        rows=[boxes[m+f'/{i:02d}-{j}'] for i in ids for j in [0,1]]
        person=det[m]=np.array([int(v['person'][0]>=.5) for v in rows])
        prop=np.array([int(next(s for c,(s,b) in v.items() if c!='person')>=.5) for v in rows])
        free=[boxes[m+f'/{i:02d}-{j}'] for i in range(24) for j in [0,1]]
        out[m]=dict(n=len(rows),person=int(person.sum()),prop=int(prop.sum()),both=int((person*prop).sum()),
                    person_only=int((person*(1-prop)).sum()),prop_only=int(((1-person)*prop).sum()),
                    neither=int(((1-person)*(1-prop)).sum()),two_props=sum(min(r[0] for r in v.values())>=.5 for v in free))
    for m in METHODS[:-1]:
        if m!='context':out[m+'_minus_context']=interval(det[m]-det['context'],np.repeat(ids,2))
    out['context_minus_reference']=interval(det['context']-det['reference'],np.repeat(ids,2))
    print(out);save('people',out)
if __name__=='__main__':report()
