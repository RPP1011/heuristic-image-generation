"""Separate exact class planning from visible detection on COCO targets in natural captions."""
import json
from pathlib import Path
from collections import Counter
from plan import read,save

def audit(g):
    ps=read('natural' if g=='natural' else 'holdout')
    targets=({f"{p['index']:02d}":p['pair'] for p in ps} if g=='natural' else
             {i:list(q['wanted'].values()) for i,q in read('fresh_targets').items()})
    boxes=read(g+'_boxes')
    plans=read(g+'_attach')
    ranks={(r['method'],r['key']):r['rank'] for r in read(g+'_scores')}
    rows={};counts={};by_object={}
    for i,wanted in targets.items():
        for j in (0,1):
            k=f'{i}-{j}';layers=plans[k]['layers']
            classes=[l['kind'] for l in layers]
            z={}
            for c in wanted:
                planned=c in classes
                found=boxes['attach/'+k][c][0]>=.5
                other=boxes['reference/'+k][c][0]>=.5
                name='person' if c=='person' else 'other'
                state=('planned' if planned else 'missing')+('_detected' if found else '_missed')
                z[c]=dict(state=state,reference=other)
                for counter in [by_object.setdefault(c,Counter()),counts.setdefault(name,Counter())]:
                    counter['targets']+=1
                    counter[state]+=1
                    counter['reference']+=int(other)
            present=all(c in classes for c in wanted)
            seen=all(boxes['attach/'+k][c][0]>=.5 for c in wanted)
            win=ranks['attach',k]==1
            rows[k]=dict(targets=z,plan=classes,all_planned=present,all_seen=seen,rank_one=win)
    dist=Counter((q['all_planned'],q['all_seen'],q['rank_one']) for q in rows.values())
    cells=[dict(all_planned=p,all_seen=d,rank_one=w,images=n) for (p,d,w),n in sorted(dist.items())]
    return dict(cells=cells,counts=counts,by_object=by_object,rows=rows)
if __name__=='__main__':
    out={g:audit(g) for g in ['fresh','natural']}
    for g,z in out.items():print(g,z['cells'],z['counts'])
    save('diagnosis',out)
