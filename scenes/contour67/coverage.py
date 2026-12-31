"""Describe broad-prompt coverage from frozen decisions. This does not score parse correctness."""
from report import read,interval
import numpy as np,json
from pathlib import Path

def report():
    rows=read('fresh_contour')
    ps=read('holdout')
    scores={(r['method'],r['key']):r['rank']==1 for r in read('fresh_scores')}
    groups={}
    for k,r in sorted(rows.items()):
        ls=r['layers']
        g='silhouette' if any('prototype' in q for q in ls) else 'other' if ls else 'background'
        groups.setdefault(g,[]).append(k)
    data={}
    for g,keys in groups.items():
        hit={m:np.array([int(scores[m,k]) for k in keys]) for m in ['vista','voted','contour','intact','accent','reference']}
        data[g]=dict(n=len(keys),parti=sum(int(k[:2])<48 for k in keys),keys=keys,
            hits={m:int(x.sum()) for m,x in hit.items()},
            contour_minus_vista=interval(hit['contour']-hit['vista'],np.array([int(k[:2]) for k in keys]),True))
    assert sum(x['n'] for x in data.values())==len(ps)*2
    return data
if __name__=='__main__':
    Path('coverage.json').write_text(json.dumps(report(),indent=1)+'\n')
