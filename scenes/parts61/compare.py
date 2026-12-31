"""Paired follow-up. Score the unsplit donor with the same post-generation probes."""
from report import read,interval
from pathlib import Path
import json,numpy as np
def compare(g):
    ps=read('holdout' if g=='fresh' else g)
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in [0,1]]
    rows=read(g+'_scores')+read('comparison/'+g+'_scores')
    scores={(r['method'],r['key']):r for r in rows}
    hashes=read('comparison/'+g+'_hashes')['whole']
    logs=read(g+'_whole')
    assert all(hashes[k][0]==logs[k]['sha'] and logs[k]['seed']==ps[int(k[:2])]['seeds'][int(k[-1])] for k in keys)
    out={};data={}
    if g=='focus':boxes={**read('binding'),**read('comparison/binding')}
    for m in ['whole','intact','learned_all','all','scrambled']:
        r=[scores[m,k] for k in keys]
        a=data[m]=dict(hit=np.array([int(v['rank']==1) for v in r]),
                    align=np.array([v['align'] for v in r]),aesthetic=np.array([v['aesthetic'] for v in r]),
                    diversity=np.repeat([v['seed_distance'] for v in r[::2]],2))
        if g=='focus':
            vals=[boxes[m+'/'+k] for k in keys]
            a['both']=np.array([int(v['left']['rank']==1 and v['right']['anchor']==1) for v in vals])
        if m=='whole':
            out['means']={f:float(v.mean()) for f,v in a.items()}
            out['hits']=int(a['hit'].sum())
            out['ms']=np.percentile([v['ms'] for v in logs.values()],[50,95]).round(2).tolist()
            if g=='focus':out['both']=int(a['both'].sum())
            if g=='fresh':
                d=read('comparison/fresh_presence')
                out['detected']=[sum(min(v.values())>=.5 for v in d.values()),len(d)]
            continue
        out['whole_minus_'+m]={f:interval(data['whole'][f]-v,np.arange(len(keys))//(8 if g=='focus' else 2),g=='fresh') for f,v in a.items()}
    return out
if __name__=='__main__':
    r={g:compare(g) for g in ['fresh','focus','natural']}
    Path('comparison.json').write_text(json.dumps(r,indent=2)+'\n')
    for k,v in r.items():print(k,v['hits'],v.get('both'),v['whole_minus_learned_all']['hit'])
    print('SUMMARY')