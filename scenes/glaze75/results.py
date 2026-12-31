"""Regenerate summary and paired bootstrap intervals from raw scores."""
from report import read,interval
from manifest import METHODS
from pathlib import Path
import numpy as np,json
def group(g):
    natural=g=='natural'
    ps=read('natural' if natural else 'holdout')
    h=read(g+'_hashes')
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in (0,1)]
    scores=read(g+'_scores')
    vs={(q['method'],q['key']):q for q in scores}
    assert len(vs)==len(scores)==len(keys)*len(METHODS)
    boxes={} if natural else read(g+'_boxes')
    logs=Path('natural.jsonl' if natural else 'reference.jsonl').read_text().splitlines()
    methods={};metrics={}
    eligible=[k for k in keys if 'joint/'+k in boxes]
    for m in METHODS:
        ref=m=='reference'
        rows=read(g+'_'+m) if not ref else {k:json.loads(v) for k,v in zip(keys,logs)}
        for k in keys:assert rows[k]['sha']==h[m][k][0] and rows[k]['seed']==ps[int(k[:2])]['seeds'][int(k[-1])]
        times=[z['seconds']*1000 if ref else z['ms'] for z in rows.values()]
        r=[vs[m,k] for k in keys]
        v=metrics[m]=dict(hit=np.array([int(s['rank']==1) for s in r]),alignment=np.array([s['align'] for s in r]),
            aesthetic=np.array([s['aesthetic'] for s in r]),diversity=np.repeat([s['seed_distance'] for s in r[::2]],2))
        s=methods[m]=dict(hits=int(v['hit'].sum()),alignment=round(float(v['alignment'].mean()),5),
            aesthetic=round(float(v['aesthetic'].mean()),5),diversity=round(float(v['diversity'].mean()),5),
            unique=len(set(x['sha'] for x in rows.values())),ms=np.percentile(times,[50,95]).round(2).tolist(),
            gpu=max(z.get('peak_gpu',0) for z in rows.values()),rss=max(z['rss_kb']*1024 if ref else z['rss'] for z in rows.values()))
        if not ref:
            mats=[l for r in rows.values() for l in r['layers'] if 'material' in l]
            s.update(changed=sum(h[m][k]!=h['joint'][k] for k in keys),
                    active=sum(row['active'] for row in rows.values()),materials=len(mats),
                    names=len({l['material'] for l in mats}),
                    explicit=sum(any(l['word'] for l in row['layers']) for row in rows.values()))
        if natural:
            margin=np.array([s['swap_margin'] for s in r]).reshape(-1,2,2)
            # Dimensions are object pair, assignment, seed. Both prompts share seed.
            both=(margin>0).all(1)
            v['both']=np.repeat(both[:,None,:],2,axis=1).flatten().astype(int)
            v['prefer']=(margin.flatten()>0).astype(int)
            v['contrast']=margin.flatten()
            same=sum(h[m][f'{i:02d}-{j}']==h[m][f'{i+1:02d}-{j}'] for i in range(0,len(ps),2) for j in (0,1))
            s.update(both=int(both.sum()),prefer=int(v['prefer'].sum()),contrast=round(float(margin.mean()),6),identical=same)
        else:
            det=[boxes[m+'/'+k] for k in eligible]
            v['complete']=np.array([int(all(t[0]>=.5 for t in row.values())) for row in det])
            s.update(detected=int(v['complete'].sum()),eligible=len(eligible),
                drawbench=int(v['hit'][:96].sum()),coco=int(v['hit'][96:].sum()))
    pairs={}
    for a,b in [(m,b) for m in METHODS[:-1] for b in ('joint','reference') if m!=b]+[('glaze','neutral'),('glaze','flat'),('glaze','extend'),('flat','extend')]:
        out=pairs[a+'_minus_'+b]={}
        for f,x in metrics[a].items():
            if f not in metrics[b]:continue
            case=eligible if f=='complete' else keys
            out[f]=interval(x-metrics[b][f],np.array([int(k[:2])//(2 if natural else 1) for k in case]),not natural and f!='complete',cut=48)
    print(g,[(m,r['hits'],r.get('detected')) for m,r in methods.items()])
    return dict(methods=methods,paired=pairs)
if __name__=='__main__':
    Path('results.json').write_text(json.dumps({g:group(g) for g in ('natural','fresh')},indent=2)+'\n')
    print('SUMMARY')
