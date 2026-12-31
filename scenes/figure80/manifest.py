"""Validate paired seeds, fixed inputs and hashes before evaluation."""
from plan import read,save,sha
from tailor import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_context')
    blend=read(g+'_blend')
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
                    assert all(v[s]==base[k][s] for s in ('setting','field','frame','proposal'))
                    assert len(v['layers'])==len(base[k]['layers'])
                    for j,(a,b) in enumerate(zip(v['layers'],base[k]['layers'])):
                        if 'figure' not in b:
                            assert a==b
                            continue
                        r=dict(a['figure'])
                        assert r.pop('style80','context')==m
                        if m not in ('context','rig'):
                            choices=r.pop('patterns')
                            assert choices==blend[k]['layers'][j]['figure']['patterns']
                            assert len({item['image'] for item in choices})==5
                            assert not set(r['images'])&{item['image'] for item in choices}
                        assert dict(a,figure=r)==b
                    if not any('figure' in l for l in v['layers']):assert v['sha']==base[k]['sha']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
