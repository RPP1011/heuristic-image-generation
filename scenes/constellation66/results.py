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
    if natural:scene=read('pairs')
    logs=Path('natural.jsonl' if natural else 'reference.jsonl').read_text().splitlines()
    methods={};metrics={}
    eligible=[k for k in keys if 'vista/'+k in boxes]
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
            fs=[q['layout'] for q in rows.values() if q['layout']]
            s.update(changed=sum(h[m][k]!=h['vista'][k] for k in keys),active=len(fs),
                     linked=sum(len(q['steps'])>1 for q in fs),missing=sum(bool(q['missing']) for q in fs))
            if m=='guard':
                for key in ['before','after']:
                    s[key]=sum(max(q['visibility'][key])>.25 for q in fs)
        det=[boxes[m+'/'+k] for k in eligible]
        v['complete']=np.array([int(all(t[0]>=.5 for t in row.values())) for row in det])
        s.update(detected=int(v['complete'].sum()),eligible=len(eligible))
        if natural:
            v['close']=np.array([int(scene[m][k].get('detected',{}).get('close',False)) for k in keys])
            s['close']=int(v['close'].sum())
            s['noperson']=int(v['hit'][:48].sum())
            s['person']=int(v['hit'][48:].sum())
            if not ref:
                matched=[k for k in keys if 'planned' in scene['vista'][k]]
                v['planerr']=np.array([scene[m][k]['planned']['error'] for k in matched])
                v['planclose']=np.array([int(scene[m][k]['planned']['close']) for k in matched])
                s.update(planned=len(matched),planclose=int(v['planclose'].sum()),planerr=round(float(v['planerr'].mean()),4))
        else:s.update(parti=int(v['hit'][:96].sum()),coco=int(v['hit'][96:].sum()))
    pairs={}
    for a,b in [('classes','vista'),('context','classes'),('context','vista'),('guard','context'),('guard','vista'),('guard','reference'),('vista','reference')]:
        out=pairs[a+'_minus_'+b]={}
        for f,x in metrics[a].items():
            if f not in metrics[b]:continue
            case=eligible if f=='complete' else matched if f.startswith('plan') else keys
            out[f]=interval(x-metrics[b][f],np.array([int(k[:2]) for k in case]),f!='complete' or natural,cut=24 if natural else 48)
    print(g,[(m,r['hits'],r.get('detected')) for m,r in methods.items()])
    return dict(methods=methods,paired=pairs)
if __name__=='__main__':
    Path('results.json').write_text(json.dumps({g:group(g) for g in ('natural','fresh')},indent=2)+'\n')
    print('SUMMARY')
