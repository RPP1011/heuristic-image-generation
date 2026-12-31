"""Evaluate the exploratory seam policy and compute the any-source block comparison."""
from report import read,interval
import numpy as np
from pathlib import Path
import json
def main():
    keys=[f'{i:02d}-{j}' for i in range(96) for j in [0,1]]
    M=['tandem','retrieval','weave','relay','cut','reference']
    source={**read('neighbors'),**read('extra/neighbors')}
    stats=read('partial')
    labels=read('fresh_targets')
    H={**read('fresh_hashes'),**read('extra/fresh_hashes')}
    B={**read('fresh_presence'),**read('extra/fresh_presence')}
    C={(v['method'],v['key']):v for v in read('fresh_scores')+read('extra/fresh_scores')}
    trace=read('extra/cut_trace')
    A=read('weave_trace')
    assert all(trace[k]['ids']==A[k]['ids'] for k in keys)
    assert len(C)==1728 and len(stats)==1152
    g=np.arange(192)//2
    mask=np.array([k[:2] in labels for k in keys])
    instances=[int(k[:2]) for k in keys if k[:2] in labels for _ in labels[k[:2]]['wanted']]
    area=np.array([trace[k]['levels'][0]['area'] for k in keys])
    assert np.all((area>=.25)&(area<=.75))
    out=dict(methods={},cut_minus={},left_area=[area.min(),area.mean(),area.max()],
        unused_first=sum(0 not in (t['levels'][0]['left'],t['levels'][0]['right']) for t in trace.values()))
    data={}
    for m in M:
        scores=[C[m,k] for k in keys]
        z=[m+'/'+k for k in keys]
        classes=[B[v] for v in z if v in B]
        assert len(classes)==sum(mask)
        d=data[m]=dict(caption=np.array([s['rank']==1 for s in scores],float),
            aesthetic=np.array([s['aesthetic'] for s in scores]),align=np.array([s['align'] for s in scores]),
            seed=np.repeat([s['seed_distance'] for s in scores[::2]],2),
            detected=np.array([a>=.5 for item in classes for a in item.values()],float),
            all_classes=np.array([min(a.values())>=.5 for a in classes],float),
            union=np.array([stats[v]['union']/256 for v in z]),single=np.array([max(stats[v]['blocks'])/256 for v in z]),
            nearest=np.array([source[v]['max'] for v in z]),
            source_first=np.array([source[v]['nearest'] in A[k]['ids'] for k,v in zip(keys,z)],float),
            best_ssim=np.array([max(stats[v]['ssim']) for v in z]))
        row=out['methods'][m]={k:round(float(x.mean()),6) for k,x in d.items()}
        row.update(unique=len(set(v[0] for v in H[m].values())),parti=int(d['caption'][:96].sum()),coco=int(d['caption'][96:].sum()),
            hits=int(d['caption'].sum()),objects=int(d['detected'].sum()),all=int(d['all_classes'].sum()),first=int(d['source_first'].sum()))
        print(m,row)
    for m in M:
        if m=='cut':continue
        out['cut_minus'][m]={name:interval(x-data[m][name],instances if name=='detected' else g[mask] if name=='all_classes' else g,len(x)==192) for name,x in data['cut'].items()}
    Path('extended.json').write_text(json.dumps(out,indent=2)+'\n')
    print('VERIFIED')
if __name__=='__main__':main()
