"""Bundle the learned bytecode and a few generated test reconstructions per rule."""
import json,base64
from pathlib import Path
from audit import instances,names
import numpy as np

def build():
    db=np.load('masks.npz')
    rows=np.load('disks.npy')
    rules=json.loads(Path('grammar.json').read_text())
    test=instances(9,rules,db,rows)
    summary=json.loads(Path('audit.json').read_text())
    examples={}
    scenes={}
    for i,d in test.items():
        ids=list(d)
        chosen=[k['examples'] for k in summary['selected'] if k['rule']==i]
        ids=list(dict.fromkeys(sum(chosen,[])+ids))[:12]
        examples[i]=[]
        for k in ids:
            r=rows[k]
            scenes[k]=[int(db['classes'][k]),r[r[:,0]>=0].tolist()]
            examples[i].append([k,d[k]])
    data=dict(rules=rules,summary=summary,examples=examples,scenes=scenes,names=names)
    page=Path('atlas.html.in').read_text().replace('__DATA__',json.dumps(data,separators=(',',':')))
    page=page.replace('__SAMPLES__',base64.b64encode(Path('samples.png').read_bytes()).decode())
    Path('shoe_atlas.html').write_text(page)
if __name__=='__main__':build()
