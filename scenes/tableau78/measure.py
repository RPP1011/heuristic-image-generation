"""Separate recognizability, placement, partial matches and occlusion."""
from plan import read,save
from manifest import METHODS
import numpy as np
def study(g):
    out={}
    pairs=read('pairs') if g=='natural' else {}
    for m in METHODS[:-1]:
        rows=read(g+'_'+m)
        traces=[r['layout'] for r in rows.values() if r['layout']]
        result=out[m]=dict(changed=len(traces),many=sum(len(r['layers'])>2 for r in rows.values()))
        if traces:
            chosen=[t['neighbors'][t['chosen']] for t in traces]
            result.update(unique_sources=len(set(v['source'] for v in chosen)),
                triple=sum(len(v['mapping'])>=3 for v in chosen),
                partial=sum(len(t['mapping'])!=len(p['layers']) for t,p in zip(chosen,[v for v in rows.values() if v['layout']])))
            for k in ['before','after']:
                h=np.concatenate([t[k]['hidden'] for t in traces])
                a=np.concatenate([t[k]['visible'] for t in traces])
                result[k]=dict(n=len(a),median_visible=round(float(np.median(a)),6),hidden_half=int((h>.5).sum()),tiny=int((a<.01).sum()))
        if pairs:
            q=[t['planned'] for t in pairs[m].values() if 'planned' in t]
            result['placement']=dict(eligible=len(q),close=sum(t['close'] for t in q),mae=np.mean([t['delta'] for t in q],0).round(5).tolist())
    return out
if __name__=='__main__':save('measure',{g:study(g) for g in ['natural','fresh']})
