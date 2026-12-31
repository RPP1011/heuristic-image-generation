"""Validate paired seeds, fixed inputs and hashes before evaluation."""
from plan import read,save,sha
from tableau import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_joint')
    h={}
    for m in METHODS:
        if m=='reference':
            lines=Path('reference.jsonl' if g=='fresh' else 'natural.jsonl').read_text().splitlines()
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
                    assert v['field']==base[k]['field']
                    assert v['setting']==base[k]['setting']
                    def shared(r,cols):return [[l.get(c) for c in cols] for l in r['layers']]
                    fixed=['kind','images','donors','word','tone','mirror','quarter','turn','strength']
                    fixed.extend(['ratio','fusion'])
                    assert shared(v,fixed)==shared(base[k],fixed)
                    assert v['frame']==base[k]['frame']
                    if v['layout']:
                        assert v['layout']['method']==m
                        assert len(v['layout']['neighbors'][0]['mapping'])>=2
                    else:assert v['sha']==base[k]['sha']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
