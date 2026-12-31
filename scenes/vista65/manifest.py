"""Validate paired seeds, identical foreground programs and hashes before evaluation."""
from plan import read,save,sha
from vista import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_gesture')
    fusion=read(g+'_fusion')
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
                    if m!='vista' or v['layers']:assert v['layers']==base[k]['layers']
                    else:assert not any(l['word'] for l in base[k]['layers'])
                    f=v['field']
                    if f:
                        assert len(set(f['images']))==3
                        for layer in v['layers']:
                            assert not set(f['images'])&set(layer['images']+layer.get('figure',{}).get('images',[]))
                        if m=='single':assert f['images']==fusion[k]['field']['images']
                        if m=='vista':assert f==fusion[k]['field']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
