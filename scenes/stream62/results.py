"""Offline comparison. Resample prompts or controlled blocks, preserving both seeds."""
from report import read,interval
from pathlib import Path
import json,numpy as np
ARMS=["intact","donor","whole","fixed","stream","quality","selected","guided","stage","reference"]
def compare(group):
    ps=read('holdout' if group=='fresh' else group)
    hashes=read(group+'_hashes')
    records=read(group+'_scores')
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in range(2)]
    scores={(v['method'],v['key']):v for v in records}
    assert len(records)==len(scores)==len(keys)*len(ARMS)
    if group=='fresh':
        det=read('fresh_presence');targets=read('fresh_targets');near=read('neighbors')
        selected=[k for k in keys if k[:2] in targets]
    else:boxes=read('binding')
    ref=Path('reference.jsonl' if group=='fresh' else 'focus.jsonl').read_text().splitlines()
    output={};metrics={}
    for m in ARMS:
        r=[scores[m,k] for k in keys]
        t=metrics[m]=dict(hit=np.array([int(v['rank']==1) for v in r]),align=np.array([v['align'] for v in r]),
            aesthetic=np.array([v['aesthetic'] for v in r]),diversity=np.repeat([v['seed_distance'] for v in r[::2]],2))
        s=output[m]=dict(hits=int(t['hit'].sum()),align=float(t['align'].mean()),aesthetic=float(t['aesthetic'].mean()),
            diversity=float(t['diversity'].mean()),unique=len({z[0] for z in hashes[m].values()}))
        if m=='reference':
            rows=[json.loads(v) for v in ref]
            times=[v['seconds']*1000 for v in rows]
            s.update(rss=max(v['rss_kb']*1024 for v in rows),gpu=max(v['peak_gpu'] for v in rows))
        else:
            original=read(group+'_'+m)
            rows=[original[k] for k in keys];times=[v['ms'] for v in rows]
            s.update(rss=max(v['rss'] for v in rows),gpu=0,empty=sum(not v['layers'] for v in rows),
                     changed=sum(hashes[m][k]!=hashes['donor'][k] for k in keys))
        assert len(rows)==len(keys)
        for k,v in zip(keys,rows):
            assert v['sha']==hashes[m][k][0] and v['seed']==ps[int(k[:2])]['seeds'][int(k[-1])]
        s['ms']=np.percentile(times,[50,95]).round(2).tolist()
        if group=='fresh':
            detection=[det[m+'/'+k] for k in selected]
            assert all(set(r)==set(targets[k[:2]]['wanted'].values()) for k,r in zip(selected,detection))
            t['detected']=np.array([int(min(v.values())>=.5) for v in detection])
            t['nearest']=np.array([near[m+'/'+k]['max'] for k in keys])
            s.update(parti=int(t['hit'][:96].sum()),coco=int(t['hit'][96:].sum()),
                nearest=np.percentile(t['nearest'],[50,95,100]).round(5).tolist(),
                detected=[int(t['detected'].sum()),len(detection)],
                multi=[sum(min(v.values())>=.5 for v in detection if len(v)>1),sum(len(v)>1 for v in detection)])
        else:
            vals=[boxes[m+'/'+k] for k in keys]
            t['subject']=np.array([int(v['left']['rank']==1) for v in vals])
            t['anchor']=np.array([int(v['right']['anchor']==1) for v in vals])
            t['both']=t['subject']*t['anchor']
            for f in ['subject','anchor','both']:s[f]=int(t[f].sum())
            edits=[v['color'] for v in vals if 'color' in v]
            s.update(color=sum(v['red_blue']>8 for v in edits),local=sum(v['red_blue']>8 and v['right']<.01 for v in edits))
    paired={}
    for a,b in [('fixed','whole'),('fixed','donor'),('stream','whole'),('stream','donor'),('stream','fixed'),
                ('quality','donor'),('selected','quality'),('selected','donor'),('guided','stream'),('guided','selected'),
                ('stage','guided'),('stage','intact'),('guided','intact'),('stage','reference'),('guided','reference'),
                ('intact','reference'),('stream','reference')]:
        paired[a+'_minus_'+b]={f:interval(x-metrics[b][f],
             np.array([int(k[:2]) for k in selected]) if f=='detected' else np.arange(len(keys))//(8 if group=='focus' else 2),
             group=='fresh' and f!='detected') for f,x in metrics[a].items()}
    print(group,[(k,v['hits'],v.get('both')) for k,v in output.items()])
    return dict(images=len(records),methods=output,paired=paired)
if __name__=='__main__':
    data={g:compare(g) for g in ['fresh','focus']}
    Path('results.json').write_text(json.dumps(data,indent=2)+'\n')
    print('SUMMARY')