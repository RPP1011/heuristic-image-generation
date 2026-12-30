"""Nearest training skeleton and mode repetition, independent of PNG uniqueness."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
from build import packed

def main():
    params=json.loads(Path('motions.json').read_text())
    records=json.loads(Path('examples.json').read_text())
    groups=defaultdict(list)
    for r in records:groups[r['name']].append(r)
    with packed('archive') as ar:
        ops=[r['program']['interaction'] for r in map(json.loads,ar.extractfile('traces.jsonl')) if r['method']=='snap']
    uses=Counter((r['name'],r['id']) for r in ops if r['active'])
    rows=[]
    for name,modes in sorted(params['modes'].items()):
        train=groups[name]
        x=np.array([r['joints'] for r in train])
        for i,m in enumerate(modes):
            d=np.linalg.norm(x-np.array(m['joints']),axis=2).mean(axis=1)
            j=int(np.argmin(d))
            rows.append(dict(name=name,id=i,nearest=[train[j]['pid'],train[j]['oid']],error=float(d[j]),uses=uses[name,i]))
    errors=[r['error'] for r in rows]
    active=[r['error'] for r in rows for _ in range(r['uses'])]
    result=dict(modes=len(rows),active=len(active),unique=len(uses),
        median=float(np.median(errors)),minimum=min(errors),active_median=float(np.median(active)),
        active_under_tenth=sum(e<.1 for e in active),most_common=uses.most_common(4),details=rows)
    Path('proximity.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print({k:v for k,v in result.items() if k!='details'})
if __name__=='__main__':main()
