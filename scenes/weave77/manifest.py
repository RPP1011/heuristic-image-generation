"""Validate paired seeds, fixed composition and hashes before evaluation."""
from plan import read,save,sha
from weave import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_joint')
    h={}
    control=read(g+'_anchor')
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
                    geom=['x','y','extent','figure']
                    assert shared(v,fixed)==shared(base[k],fixed)
                    assert v['frame']==base[k]['frame']
                    assert shared(v,geom+['ratio'])==shared(base[k],geom+['ratio'])
                    if m!='joint':
                        for l,u in zip(v['layers'],control[k]['layers']):
                            if 'figure' in l:continue
                            assert l['alpha']==u['alpha']
                            op=l['quilt']
                            assert op['method']==m and {**op,'method':'anchor'}==u['quilt']
                            assert len(set(op['images']))==len(op['images'])
                            assert abs(sum(l['coverage'])-1)<1e-3
                            if m in ('bands','seam','weave'):
                                assert len(l['coverage'])==len(op['ids'])
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
