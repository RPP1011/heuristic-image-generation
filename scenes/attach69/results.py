"""Regenerate summary and paired bootstrap intervals from raw scores."""
from report import read,interval
from manifest import METHODS
from pathlib import Path
import numpy as np,json
def group(g):
    natural=g=='natural'
    ps=read('holdout' if g=='fresh' else g)
    h=read(g+'_hashes')
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in (0,1)]
    scores=read(g+'_scores')
    vs={(q['method'],q['key']):q for q in scores}
    assert len(vs)==len(scores)==len(keys)*len(METHODS)
    boxes=read(g+'_boxes')
    logs=Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()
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
            base=read(g+'_vista')
            active=[k for k in keys if rows[k]['op']]
            s.update(changed=sum(h[m][k]!=h['vista'][k] for k in keys),active=len(active),
                     blanks=sum(not x['layers'] for x in rows.values()),
                     filled=sum(not base[k]['layers'] and bool(rows[k]['layers']) for k in keys),
                     won=sum(vs[m,k]['rank']==1 and vs['vista',k]['rank']>1 for k in keys),
                     lost=sum(vs[m,k]['rank']>1 and vs['vista',k]['rank']==1 for k in keys))
        if g=='focus':
            z=np.array([u['action_margin'] for u in r])
            # For each contrast and seed compare both possible assignments of the images.
            preference=z.reshape(-1,2,2)
            delta=preference[:,0,:]+preference[:,1,:]
            matched=(delta>0)+.5*(delta==0)
            both=(preference>0).all(axis=1)
            v.update(assignment=np.repeat(matched[:,None,:],2,1).reshape(-1),
                     both=np.repeat(both[:,None,:],2,1).reshape(-1).astype(int),
                     action=(z>0).astype(int),margin=z,
                     object=np.array([int(u['object_rank']==1) for u in r]))
            s.update(assignment=float(matched.sum()),ties=int((delta==0).sum()),both=int(both.sum()),
                     head=float(matched[:12].sum()),beside=float(matched[12:].sum()),
                     action=int(v['action'].sum()),margin=round(float(z.mean()),6),
                     object=int(v['object'].sum()),object_head=int(v['object'][:48].sum()))
        det=[boxes[m+'/'+k] for k in eligible]
        v['complete']=np.array([int(all(t[0]>=.5 for t in row.values())) for row in det])
        s.update(detected=int(v['complete'].sum()),eligible=len(eligible))
        if g=='focus':
            s['people']=sum(t['person'][0]>=.5 for t in det)
            s['pair_hits']=int(v['complete'][48:].sum())
            s['prop_hits']=sum(t[ps[i//2]['object']][0]>=.5 for i,t in enumerate(det) if i>=48)
        if natural:
            s['noperson']=int(v['hit'][:48].sum())
            s['person']=int(v['hit'][48:].sum())
        elif g=='fresh':s.update(parti=int(v['hit'][:96].sum()),coco=int(v['hit'][96:].sum()))
    pairs={}
    for a,b in [('anchor','neutral'),('attach','neutral'),('attach','anchor'),('attach','vista'),('attach','reference'),('vista','reference')]:
        out=pairs[a+'_minus_'+b]={}
        for f,x in metrics[a].items():
            if f not in metrics[b]:continue
            case=eligible if f=='complete' else keys
            out[f]=interval(x-metrics[b][f],np.array([int(k[:2])//(2 if g=='focus' else 1) for k in case]),f!='complete' or g!='fresh',cut=12 if g=='focus' else 24 if natural else 48)
    print(g,[(m,r['hits'],r.get('detected')) for m,r in methods.items()])
    return dict(methods=methods,paired=pairs)
if __name__=='__main__':
    Path('results.json').write_text(json.dumps({g:group(g) for g in ('natural','fresh','focus')},indent=2)+'\n')
    print('SUMMARY')
