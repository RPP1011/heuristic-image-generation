"""Paired table detection for fresh prompts with table mentions and table annotations."""
import json
from pathlib import Path
from build import packed
import numpy as np
from analyze import summary

def evaluate():
    labels=json.loads(Path('confirm/prompts.json').read_text())
    forbidden=set(json.loads(Path('gallery.json').read_text()))
    for f in ['prompts.json','observed/prompts.json']:
        forbidden.update(p.get('image') for p in json.loads(Path(f).read_text()))
    assert len(labels)==len({p['image'] for p in labels})==48
    assert not forbidden.intersection(p['image'] for p in labels)
    with packed('confirm/archive') as ar:
        det=json.load(ar.extractfile('detections.json'))
        scores=json.load(ar.extractfile('scores.json'))
        hashes={k:h for h,k in (line.decode().split() for line in ar.extractfile('hashes.txt'))}
        plans={(r['method'],r['key']):r['program'] for r in map(json.loads,ar.extractfile('traces.jsonl'))}
    assert len(scores)==len(hashes)==len(det)==384 and len(plans)==288
    keys=[f'{i:02d}-{j}' for i in range(48) for j in (0,1)]
    counts=0
    for key in keys:
        a=plans['contact',key]['objects']
        b=plans['solid',key]['objects']
        assert [(o['name'],o['box']) for o in a]==[(o['name'],o['box']) for o in b]
        if any(o['name']=='dining table' for o in a):counts+=1
        else:assert len({hashes[m+'/'+key+'.png'] for m in ['contact','solid','seat']})==1
    results={'draws':len(keys),'planned_table':counts}
    fields=['detect_30','detect_50','detect_70','retrieval','aesthetic','align']
    for m in ['contact','solid','seat','reference']:
        rows=sorted([r for r in scores if r['method']==m],key=lambda r:r['key'])
        values=[]
        for r,k in zip(rows,keys):
            assert r['key']==k
            z=det[m+'/'+k].get('dining table',[0])[0]
            values.append([z>=.30,z>=.50,z>=.70,r['rank']==1,r['aesthetic'],r['align']])
        a=np.array(values).reshape(48,2,len(fields)).mean(1)
        results[m]={n:(int(x.sum()*2) if j<4 else float(x.mean())) for j,(n,x) in enumerate(zip(fields,a.T))}
        results[m]['seed_distance']=float(np.mean([r['seed_distance'] for r in rows[::2]]))
        results[m]['unique']=len({hashes[m+'/'+k+'.png'] for k in keys})
        if m=='contact':base=a
        else:results[m]['change_from_contact']={n:summary(x) for n,x in zip(fields,(a-base).T)}
    print(json.dumps(results,indent=2))
if __name__=='__main__':evaluate()
