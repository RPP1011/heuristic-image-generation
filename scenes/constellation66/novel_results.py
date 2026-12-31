"""Describe held-out compositions without assuming the reference training set is known."""
from report import read,interval
from manifest import METHODS
from plan import save
from pathlib import Path
from collections import Counter
import numpy as np,json

def summary():
    boxes=read('focus_boxes')
    scores={(r['method'],r['key']):r for r in read('focus_scores')}
    h=read('focus_hashes')
    ps=read('focus');keys=sorted(h['vista'])
    vals={};out={}
    for m in METHODS:
        ref=m=='reference'
        rows={k:json.loads(l) for k,l in zip(keys,Path('focus.jsonl').read_text().splitlines())} if ref else read('focus_'+m)
        for k in keys:assert rows[k]['sha']==h[m][k][0]
        count=np.array([sum(z[0]>=.5 for z in boxes[m+'/'+k].values()) for k in keys])
        hits=np.array([int(scores[m,k]['rank']==1) for k in keys])
        v=vals[m]=dict(hit=hits,count=count,all3=(count==3).astype(int))
        r=out[m]=dict(hits=int(hits.sum()),all3=int(v['all3'].sum()),hist=np.bincount(count,minlength=4).tolist(),
            objects=int(count.sum()),aesthetic=round(float(np.mean([scores[m,k]['aesthetic'] for k in keys])),5),
            diversity=round(float(np.mean([scores[m,k]['seed_distance'] for k in keys[::2]])),5),
            unique=len(set(x['sha'] for x in rows.values())))
        if ref:continue
        active=linked=matched=full=0
        for k in keys:
            row=rows[k]
            names=[l['kind'] for l in row['layers']]
            exact=Counter(names)==Counter(ps[int(k[:2])]['pair'])
            matched+=int(exact)
            op=row['layout']
            if not op:continue
            active+=1
            linked+=int(len(op['steps'])>1)
            if exact and not op['missing']:
                assert len(op['steps'])==2 and len(set(s['image'] for s in op['steps']))==2
                full+=1
        r.update(active=active,linked=linked,exact=matched,full=full)
        if m=='guard':
            for key in ['before','after']:
                r[key]=sum(max(x['layout']['visibility'][key])>.25 for x in rows.values() if x['layout'])
    paired={}
    for a,b in [('context','classes'),('guard','context'),('guard','vista'),('guard','reference')]:
        paired[a+'_minus_'+b]={k:interval(v-vals[b][k],np.arange(len(keys))//2) for k,v in vals[a].items()}
    return dict(methods=out,paired=paired)
if __name__=='__main__':
    result=summary()
    save('novel_results',result)
    print(result['methods'])
