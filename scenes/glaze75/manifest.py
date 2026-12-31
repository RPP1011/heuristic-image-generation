"""Validate paired seeds, fixed composition and hashes before evaluation."""
from plan import read,save,sha
from glaze import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_joint')
    h={};flat=read(g+'_flat')

    for m in METHODS:
        if m=='reference':
            lines=Path('reference.jsonl' if g=='fresh' else 'natural.jsonl').read_text().splitlines()
            rows={f'{i//2:02d}-{i%2}':json.loads(v) for i,v in enumerate(lines)}
        else:rows=read(g+'_'+m)
        assert len(rows)==2*len(ps)
        if g=='natural':assert all(q['seeds']==ps[i^1]['seeds'] for i,q in enumerate(ps))
        h[m]={}
        for i,q in enumerate(ps):
            for j,seed in enumerate(q['seeds']):
                k=f'{i:02d}-{j}';v=rows[k]
                assert v['seed']==seed
                if m=='reference':assert i==v['index']
                else:
                    assert v['field']==base[k]['field']
                    assert v['setting']==base[k]['setting']
                    if not v['active']:assert v['sha']==base[k]['sha']
                    if m in ('neutral','glaze'):
                        def shape(z):return [[l.get(q) for q in ('kind','x','y','extent','alpha','mirror','control','donors')] for l in z['layers']]
                        assert v['active']==flat[k]['active'] and shape(v)==shape(flat[k])
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
