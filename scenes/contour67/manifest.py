"""Validate paired seeds, fixed composition and hashes before evaluation."""
from plan import read,save,sha
from contour import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_vista')
    other=read(g+'_contour')
    voted=read(g+'_voted')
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
                    def identities(obj):
                        return [[l.get(a) for a in ('kind','word','tone','x','y','extent','figure')] for l in obj['layers']]
                    assert identities(v)==identities(base[k])
                    assert v['setting']==base[k]['setting']
                    compare=base if m in ['vista','intact'] else voted
                    assert [l['donors'] for l in v['layers']]==[l['donors'] for l in compare[k]['layers']]
                    if m=='accent':
                        assert v['layers']==other[k]['layers']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
