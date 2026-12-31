"""Recompute the post hoc fourth cell of the pose × background comparison."""
from report import read,interval
from pathlib import Path
import numpy as np,json

def stats(g):
    scores=read('extra/'+g+'_scores')+read(g+'_scores')
    S={(r['method'],r['key']):r for r in scores}
    boxes={**read('extra/'+g+'_boxes'),**read(g+'_boxes')}
    H=read('extra/'+g+'_hashes')['combined']
    T=read('extra/'+g+'_trace')
    stencil=read(g+'_stencil')
    regular=read(g+'_hashes')['context']
    assert len(H)==len(stencil)==(192 if g=='fresh' else 96)
    keys=sorted(H)
    assert all(regular[k]==H[k] for k in keys if not stencil[k]['active'])
    out=dict(n=len(keys),same=sum(H[k]==regular[k] for k in keys),
             ms=np.percentile([T[k]['ms'] for k in keys],[50,95]).round(3).tolist(),
             rss=max(T[k]['rss'] for k in keys),methods={},paired={})
    groups=np.array([int(k[:2]) for k in keys])
    selected=[k for k in keys if 'combined/'+k in boxes]
    arrays={}
    for m in ['straight','stencil','context','combined','reference']:
        a=arrays[m]={}
        a['hit']=np.array([S[m,k]['rank']==1 for k in keys],float)
        a['aesthetic']=np.array([S[m,k]['aesthetic'] for k in keys])
        a['detected']=np.array([min(v[0] for v in boxes[m+'/'+k].values())>=.5 for k in selected],float)
        out['methods'][m]=dict(hit=int(a['hit'].sum()),aesthetic=float(a['aesthetic'].mean()),
            all_classes=[int(a['detected'].sum()),len(selected)],
            active=[int(a['hit'][[stencil[k]['active'] for k in keys]].sum()),sum(stencil[k]['active'] for k in keys)])
    for name in ['straight','context','reference','interaction']:
        effect=out['paired'][name]={}
        for metric,v in arrays['combined'].items():
            if name=='interaction':
                d=arrays['context'][metric]-arrays['stencil'][metric]-v+arrays['straight'][metric]
            else:d=v-arrays[name][metric]
            effect[metric]=interval(d,np.array([int(k[:2]) for k in selected]) if metric=='detected' else groups,
                                    g=='fresh' and metric!='detected')
    print(g,out['methods']['combined'],out['paired']['straight'])
    return out
if __name__=='__main__':
    Path('cross.json').write_text(json.dumps({g:stats(g) for g in ['fresh','natural']},indent=2)+'\n')
    print('CROSSED')
