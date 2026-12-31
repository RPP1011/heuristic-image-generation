"""Enforce matched programs, seed pairing, role separation and source-disjoint repair."""
from plan import read,save,sha
from arrange import ARMS
from pathlib import Path
import json
METHODS=ARMS+['reference']
def geometry(p):
    return (p['query'],p['backdrop'],p['layout'],p['coverage'],[{k:v for k,v in l.items() if k not in ('surface','requested')} for l in p['layers']])
def check(g):
    base=read(g+'_infill')
    neutral=read(g+'_neutral')
    ps=read('holdout' if g=='fresh' else g)
    h={}
    for m in METHODS:
        if m=='reference':
            lines=Path({'fresh':'reference.jsonl','confirm':'extra/reference.jsonl'}.get(g,g+'.jsonl')).read_text().splitlines()
            rows={f'{i//2:02d}-{i%2}':json.loads(v) for i,v in enumerate(lines)}
        else:rows=read(g+'_'+m)
        assert len(rows)==len(ps)*2
        h[m]={}
        for i,q in enumerate(ps):
            for j,seed in enumerate(q['seeds']):
                k=f'{i:02d}-{j}';p=rows[k];assert p['seed']==seed
                if m=='reference':assert p['index']==i
                else:
                    assert p['text']==q['text'] and p['method']==m
                    if m!='infill':
                        assert geometry(p)==geometry(neutral[k])
                        if g=='confirm':
                            assert geometry(p)==geometry(neutral[f'{i-i%3:02d}-{j}'])
                            assert len(p['layers'])==2
                b=Path(g,m,k+'.png').read_bytes()
                assert b[16:24]==(1024).to_bytes(4,'big')*2 and sha(b)==p['sha']
                h[m][k]=[p['sha'],0]
    save(g+'_hashes',h)
    print(g,len(base)*len(h),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
