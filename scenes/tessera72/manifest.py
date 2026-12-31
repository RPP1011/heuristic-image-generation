"""Validate paired seeds, fixed composition and hashes before evaluation."""
from plan import read,save,sha
from tessera import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_vista')
    h={}
    center=read(g+'_center');whole=read(g+'_whole');split=read(g+'_split')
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
                    if m in generators[2:]:
                        assert v['frame']==center[k]['frame']
                        assert shared(v,geom+['ratio'])==shared(center[k],geom+['ratio'])
                        for l,u,w in zip(v['layers'],whole[k]['layers'],split[k]['layers']):
                            if 'figure' in l:continue
                            op=l['tree']
                            assert op['ids']==u['tree']['ids'] and len(op['shape']) in (0,1,5)
                            if m in ('tessera','split'):
                                assert l['alpha']==w['alpha'] and op['shape']==w['tree']['shape']
                                assert op['shape'][:1]==u['tree']['shape'][:1]
                                if m=='tessera':assert op['color']==op['shape']
                        if not any(len(l.get('tree',{}).get('shape',[]))==5 for l in v['layers']) and m!='center':
                            assert v['sha']==whole[k]['sha']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
