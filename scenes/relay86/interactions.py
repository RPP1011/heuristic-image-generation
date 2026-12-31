"""Count affected examples, geometry reuse, outline fit and planned gap."""
from plan import read,save
from collections import Counter
from report import interval
import numpy as np

def report():
    out={};all_sources=Counter()
    for g in ['fresh','natural','focus']:
        logs=read(g+'_relay');old=read(g+'_folio')
        scores={(r['method'],r['key']):r for r in read(g+'_scores')}
        subsets=[g] if g=='fresh' else ['former','unseen'] if g=='natural' else ['action','other']
        for i,name in enumerate(subsets):
            keys=[k for k in sorted(logs) if g=='fresh' or (int(k[:2])//16 if g=='natural' else int(k[:2])%2)==i]
            ops=[v for k in keys for v in logs[k]['links86']]
            changed=[k for k in keys if old[k]['sha']!=logs[k]['sha']]
            r=dict(images=len(keys),operations=len(ops),changed=len(changed),
                   links=sum(bool(logs[k]['links86']) for k in keys),
                   people=sum(any('figure' in l for l in logs[k]['layers']) for k in keys),
                   potential=sum(any('figure' in l for l in logs[k]['layers']) and any('figure' not in l for l in logs[k]['layers']) for k in keys))
            if changed:
                r['hits']={m:sum(scores[m,k]['rank']==1 for k in changed) for m in ['folio','pose','paired','aligned','relay','reference']}
                margin=np.array([scores['relay',k]['align']-scores['folio',k]['align'] for k in changed])
                r['alignment_delta']=interval(margin,np.array([int(k[:2]) for k in changed]))
            for field in ('overlap','pin'):
                cases=[t[field] for t in ops if t.get(field)]
                if cases:
                    z=np.array([q['gap'] for q in cases] if field=='pin' else cases)
                    r[field]=dict(n=len(z),changed=int((z[:,0]!=z[:,1]).sum()),before_after=z.mean(0).round(6).tolist())
            all_sources.update(t['source'][0] for t in ops)
            out[name]=r
    out['source_use']=dict(uses=sum(all_sources.values()),unique=len(all_sources),frequent=all_sources.most_common(5))
    save('interactions',out)
    print(out['fresh'])
if __name__=='__main__':report()
