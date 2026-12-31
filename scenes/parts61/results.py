"""Paired evaluation of exactly one fixed draw per method, prompt and seed."""
from report import read,interval
from pathlib import Path
import json,numpy as np
PRIOR='../contrast59/'
def evaluate(group):
    ps=read('holdout' if group=='fresh' else group)
    records=read(group+'_scores')
    ref=[r for r in read(PRIOR+group+'_scores') if r['method']=='reference']
    keys=[f'{p["index"]:02d}-{j}' for p in ps for j in range(2)]
    scores={(r['method'],r['key']):r for r in records+ref}
    assert len(scores)==len(records)+len(ref)==len(keys)*9
    hashes=read(group+'_hashes')
    if group=='focus':
        B=read('binding')
        B.update({k:v for k,v in read(PRIOR+'binding').items() if k.startswith('reference/')})
    if group=='fresh':
        det=read('fresh_presence')
        indices=[k for k in keys if k[:2] in read('fresh_targets')]
    data={};summary={}
    for m in ('intact','blank','matched','wrong','all','scrambled','learned','learned_all','reference'):
        values=[scores[m,k] for k in keys]
        t=data[m]=dict(hit=np.array([int(v['rank']==1) for v in values]),
              aesthetic=np.array([v['aesthetic'] for v in values]),
              align=np.array([v['align'] for v in values]),
              diversity=np.repeat([v['seed_distance'] for v in values[::2]],2))
        s=summary[m]=dict(hits=int(t['hit'].sum()),aesthetic=float(t['aesthetic'].mean()),
                         align=float(t['align'].mean()),diversity=float(t['diversity'].mean()))
        if m!='reference':
            rows=read(group+'_'+m)
            assert all(rows[k]['sha']==hashes[m][k][0] and rows[k]['seed']==ps[int(k[:2])]['seeds'][int(k[-1])] for k in keys)
            s.update(ms=np.percentile([rows[k]['ms'] for k in keys],[50,95]).round(2).tolist(),
                     rss=max(v['rss'] for v in rows.values()),unique=len({r['sha'] for r in rows.values()}),
                     blank=sum(not r['layers'] for r in rows.values()))
        if group=='fresh':
            s.update(parti=int(t['hit'][:96].sum()),coco=int(t['hit'][96:].sum()))
            if m!='reference':
                s['detected']=[sum(min(det[m+'/'+k].values())>=.5 for k in indices),len(indices)]
        if group=='focus':
            clips=[B[m+'/'+k] for k in keys]
            t['subject']=np.array([int(v['left']['rank']==1) for v in clips])
            t['anchor']=np.array([int(v['right']['anchor']==1) for v in clips])
            t['both']=t['subject']*t['anchor']
            for field in ['subject','anchor','both']:s[field]=int(t[field].sum())
            edits=[v['color'] for v in clips if 'color' in v]
            s['color']=sum(v['red_blue']>8 for v in edits)
            s['local']=sum(v['red_blue']>8 and v['right']<.01 for v in edits)
    ix=np.arange(len(keys))//(8 if group=='focus' else 2)
    pairs={}
    for a,b in [('matched','wrong'),('matched','blank'),('matched','intact'),('all','scrambled'),
                ('all','intact'),('learned','matched'),('learned','blank'),('learned','intact'),
                ('learned_all','all'),('learned_all','scrambled'),('learned_all','intact'),('intact','reference'),
                ('learned','reference')]:
        pairs[a+'_minus_'+b]={f:interval(v-data[b][f],ix,group=='fresh') for f,v in data[a].items()}
    print(group,[(m,s['hits'],s.get('both')) for m,s in summary.items()])
    return dict(images_per_method=len(keys),methods=summary,paired=pairs)
if __name__=='__main__':
    out={g:evaluate(g) for g in ['fresh','focus','natural']}
    Path('results.json').write_text(json.dumps(out,indent=2)+'\n')