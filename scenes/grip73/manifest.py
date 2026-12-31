"""Validate paired seeds, fixed composition and hashes before evaluation."""
from plan import read,save,sha
from grip import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_joint')
    h={}
    transfer=read(g+'_transfer');grip=read(g+'_grip')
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
                    fixed=['kind','images','donors','word','tone','mirror','turn','strength','fusion','ratio']
                    assert shared(v,fixed)==shared(base[k],fixed)
                    assert v['frame']==base[k]['frame']
                    if m!='framed':
                        assert shared(v,['extent','alpha','quarter','figure'])==shared(base[k],['extent','alpha','quarter','figure'])
                    if m in ('wrist','opposite','framed'):
                        other=(grip if m=='framed' else transfer)[k]['grip']
                        assert bool(v['grip'])==bool(other)
                        if other:assert all(other[f]==v['grip'][f] for f in ['actor','object','decision','rest'])
                    if v['grip'] is None:assert v['sha']==base[k]['sha']
                    elif m!='framed':
                        for slot,l in enumerate(v['layers']):
                            if slot!=v['grip']['object']:assert l==base[k]['layers'][slot]
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
