"""Regenerate tables and paired intervals from the archived logs without GPU models."""
from report import read,interval
from manifest import METHODS as base_methods
METHODS=[*base_methods[:-1],'aspect','reference']
from pathlib import Path
import numpy as np,json
def group(g):
    natural=g=='natural'
    ps=read('natural' if natural else 'holdout')
    H=read(g+'_hashes')
    H['aspect']={k:[r['sha'],0] for k,r in read(g+'_aspect').items()}
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in (0,1)]
    scores=read(g+'_scores')+read(g+'_aspect_scores')
    vs={(q['method'],q['key']):q for q in scores}
    assert len(vs)==len(scores)==len(keys)*len(METHODS)
    boxes={**read(g+'_boxes'),**read(g+'_aspect_boxes')}
    if natural:kp={**read('keypoints'),**read('aspect_keypoints')}
    au=read('audit')
    logs=Path('natural.jsonl' if natural else 'reference.jsonl').read_text().splitlines()
    methods={};metrics={}
    eligible=[k for k in keys if 'space/'+k in boxes]
    for m in METHODS:
        ref=m=='reference'
        rows=read(g+'_'+m) if not ref else {k:json.loads(v) for k,v in zip(keys,logs)}
        for k in keys:
            assert rows[k]['sha']==H[m][k][0] and rows[k]['seed']==ps[int(k[:2])]['seeds'][int(k[-1])]
        times=[z['seconds']*1000 if ref else z['ms'] for z in rows.values()]
        r=[vs[m,k] for k in keys]
        det=[boxes[m+'/'+k] for k in eligible]
        v=metrics[m]=dict(hit=np.array([int(s['rank']==1) for s in r]),alignment=np.array([s['align'] for s in r]),
            aesthetic=np.array([s['aesthetic'] for s in r]),diversity=np.repeat([s['seed_distance'] for s in r[::2]],2),
            complete=np.array([int(all(t[0]>=.5 for t in row.values())) for row in det]))
        s=methods[m]=dict(hits=int(v['hit'].sum()),alignment=round(float(v['alignment'].mean()),5),
            aesthetic=round(float(v['aesthetic'].mean()),5),diversity=round(float(v['diversity'].mean()),5),
            detected=int(v['complete'].sum()),eligible=len(eligible),unique=len(set(x['sha'] for x in rows.values())),
            ms=np.percentile(times,[50,95]).round(2).tolist(),gpu=max(z.get('peak_gpu',0) for z in rows.values()),
            rss=max(z['rss_kb']*1024 if ref else z['rss'] for z in rows.values()))
        if not ref:s.update(changed=sum(H[m][k]!=H['space'][k] for k in keys))
        if m not in ('space','reference'):
            detail=au[g+'/'+m]
            s.update(active=detail['active'],paired=detail['paired'],
                     ik=sum('after' in q for q in detail['figures']),
                     moved=sum(q['after']<q['before']-.01 for q in detail['figures'] if 'after' in q))
        if natural:
            v['person']=np.array([int(t['person'][0]>=.5) for t in det])
            v['props']=np.array([int(all(q[0]>=.5 for key,q in t.items() if key!='person')) for t in det])
            v['pose']=np.array([int(kp[m+'/'+k]['count']>0) for k in keys])
            s.update({f:int(v[f].sum()) for f in ['person','props','pose']})
            observed=[kp[m+'/'+k]['matched'] for k in keys if 'matched' in kp[m+'/'+k]]
            if observed:s.update(matched=sum(observed),total=13*len(observed))
        else:s.update(parti=int(v['hit'][:96].sum()),coco=int(v['hit'][96:].sum()))
    pairs={}
    for a,b in [('idle','space'),('gesture','idle'),('joint','gesture'),('reach','joint'),('bundle','reach'),('aspect','bundle'),('aspect','reach'),('aspect','reference'),('gesture','reference'),
                ('gesture','space'),('joint','space'),('reach','space'),('bundle','space'),
                ('reach','reference'),('bundle','reference'),('space','reference')]:
        out=pairs[a+'_minus_'+b]={}
        for f,x in metrics[a].items():
            case=eligible if f=='complete' else keys
            out[f]=interval(x-metrics[b][f],np.array([int(k[:2]) for k in case]),not natural and f!='complete')
    print(g,[(m,r['hits'],r['detected']) for m,r in methods.items()])
    return dict(methods=methods,paired=pairs)
if __name__=='__main__':
    Path('results.json').write_text(json.dumps({g:group(g) for g in ('natural','fresh')},indent=2)+'\n')
    print('SUMMARY')