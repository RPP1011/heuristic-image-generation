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
    boxes=read(g+'_boxes')
    logs=Path('natural.jsonl' if natural else 'reference.jsonl').read_text().splitlines()
    methods={};metrics={}
    eligible=[k for k in keys if 'separate/'+k in boxes]
    assert len(eligible)==(64 if natural else 2*len(read('fresh_targets')))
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
            ls=[l for r in rows.values() for l in r['layers'] if 'figure' not in l]
            s.update(changed=sum(h[m][k]!=h['separate'][k] for k in keys),props=len(ls),
                     with_props=sum(any('figure' not in l for l in r['layers']) for r in rows.values()),
                     drawings=len({l['source'] for l in ls}))
        det=[boxes[m+'/'+k] for k in eligible]
        v['complete']=np.array([int(all(t[0]>=.5 for t in row.values())) for row in det])
        s.update(detected=int(v['complete'].sum()),eligible=len(eligible))
        if natural:
            s['person']=sum(int(v['hit'][j]) for j in range(len(keys)) if 'person' in ps[j//2]['pair'])
        else:s.update(flickr=sum(int(v['hit'][j]) for j in range(96) if ps[j//2]['group']=='flickr'),complex=sum(int(v['hit'][j]) for j in range(96) if ps[j//2]['group']=='complex'),coco=int(v['hit'][96:].sum()))
    if natural:
        allpairs=read('pairs')
        for m in METHODS:
            rows=allpairs[m]
            metrics[m]['close']=np.array([int(rows[k].get('detected',{}).get('close',False)) for k in keys])
            methods[m]['close']=int(metrics[m]['close'].sum())
            subset=[j for j,k in enumerate(keys) if max(ps[int(k[:2])]['instances'])==1]
            methods[m]['single']=dict(n=len(subset),both=int(metrics[m]['complete'][subset].sum()),close=int(metrics[m]['close'][subset].sum()))
        for m in METHODS:
            for key,idx in [('previous',slice(0,32)),('new',slice(32,64))]:
                methods[m][key]={f:int(metrics[m][f][idx].sum()) for f in ('hit','complete','close')}
    pairs={}
    for a,b in [(m,b) for m in METHODS[:-1] for b in ('separate','reference') if m!=b]+[('placed','unfiltered'),('placed','linked'),('lit','placed'),('cutwork','lit'),('cutwork','placed')]:
        out=pairs[a+'_minus_'+b]={}
        for f,x in metrics[a].items():
            if f not in metrics[b]:continue
            case=eligible if f=='complete' else keys
            out[f]=interval(x-metrics[b][f],np.array([int(k[:2]) for k in case]),f!='complete' or natural,cut=16 if natural else 48)
    print(g,[(m,r['hits'],r.get('detected')) for m,r in methods.items()])
    return dict(methods=methods,paired=pairs)
if __name__=='__main__':
    Path('results.json').write_text(json.dumps({g:group(g) for g in ('natural','fresh')},indent=2)+'\n')
    print('SUMMARY')
