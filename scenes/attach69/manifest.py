"""Validate paired seeds, unchanged decisions for untouched prompts and hashes before evaluation."""
from plan import read,save,sha
from attach import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_vista')
    h={}
    for m in METHODS:
        if m=='reference':
            lines=Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()
            rows={f'{i//2:02d}-{i%2}':json.loads(v) for i,v in enumerate(lines)}
        else:rows=read(g+'_'+m)
        assert len(rows)==2*len(ps)
        h[m]={}
        for i,q in enumerate(ps):
            for j,seed in enumerate(q['seeds']):
                k=f'{i:02d}-{j}';v=rows[k]
                assert v['seed']==seed
                if m=='reference':assert i==v['index']
                else:
                    if not v['op']:
                        assert v['sha']==base[k]['sha'] and v['layers']==base[k]['layers']
                    if g=='focus' and m!='vista':
                        other=rows[f'{i^1:02d}-{j}']
                        assert v['op'] and other['op']
                        assert v['op']['digest']==other['op']['digest']
                        assert v['op']['canonical']==other['op']['canonical']
                        assert v['field']==other['field']
                        assert v['layers'][0]==other['layers'][0]
                        assert all(v['layers'][1][f]==other['layers'][1][f] for f in v['layers'][1] if f not in ('x','y'))
                        assert (v['sha']==other['sha'])==(m=='neutral')
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh','focus'):check(g)
