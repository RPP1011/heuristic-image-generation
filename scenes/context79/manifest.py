"""Validate paired seeds, fixed inputs and hashes before evaluation."""
from plan import read,save,sha
from context import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_joint')
    read_nouns=read(g+'_nouns');combined=read(g+'_context')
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
                    assert all('figure' in q or q['fusion']['rule']=='alloy' for q in v['layers'])
                    if m!='joint':
                        assert v['proposal']['method']==m
                        if m=='scene':
                            assert v['layers']==base[k]['layers']
                        if m in ('context','coupled'):
                            assert v['proposal']['added']==read_nouns[k]['proposal']['added']
                        if m=='coupled':
                            def fixed(r):return [(l['kind'],l['donors'],l['images'],l['tone']) for l in r['layers']]
                            assert fixed(v)==fixed(combined[k])
                            assert v['field']==combined[k]['field']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
