"""Separate the reach of the intervention from its measured benefit."""
from plan import read,save
from manifest import METHODS
from report import interval
import numpy as np

def run():
    out={}
    for g in ('fresh','natural','focus','confirm'):
        h=read(g+'_hashes')
        plans=read(g+'_infill')
        scores={(q['method'],q['key']):q for q in read(g+'_scores')}
        keys=sorted(plans)
        layers=[l for k in keys for l in plans[k]['layers']]
        done=[l for l in layers if l.get('added')]
        changed=[k for k in keys if h['infill'][k]!=h['cutwork'][k]]
        r=out[g]=dict(n=len(keys),layers=len(layers),unknown=sum(bool(l['unknown']) for l in layers),
            repaired=len(done),border=sum(bool(np.sum(l['padding'])) for l in done),
            attempts=sum(any(v.get('added') for v in plans[k]['layers']) for k in keys),
            donors=len({n['source'] for v in done for n in v.get('neighbors',[])}),
            additions_px=sum(l.get('added',0) for l in done),
            changed={m:sum(h[m][k]!=h['cutwork'][k] for k in keys) for m in h if m!='reference'},
            changed_keys=changed)
        if changed:
            for name in ['align','aesthetic','hit']:
                def value(m,k):
                    v=scores[m,k]
                    return int(v['rank']==1) if name=='hit' else v[name]
                diff=np.array([value('infill',k)-value('cutwork',k) for k in changed])
                r[name+'_affected']=interval(diff,np.array([int(k[:2]) for k in changed]),False)
        if g=='focus':
            boxes=read('focus_boxes')
            for m in METHODS:
                rows=[boxes[m+'/'+k] for k in keys]
                assert all(len(w)==2 for w in rows)
                r[m]=dict(both=sum(all(c>=.5 for c,_ in w.values()) for w in rows),
                    hits=sum(scores[m,k]['rank']==1 for k in keys))
    save('effects',out)
    print({g:[v['changed']['infill'],v.get('hit_affected')] for g,v in out.items()})
if __name__=='__main__':run()
