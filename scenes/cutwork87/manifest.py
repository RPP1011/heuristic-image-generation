"""Enforce matched programs, seed pairing, role separation and depth-only edits."""
from plan import read,save,sha
from arrange import ARMS
from pathlib import Path
import json
METHODS=ARMS+['reference']
def check(g):
    base=read(g+'_placed')
    ps=read('holdout' if g=='fresh' else g)
    h={}
    for m in METHODS:
        if m=='reference':
            lines=Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()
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
                    ids=p['sources']+[v['id'] for v in p['backdrop']['sources']]
                    if p['layout']:ids.append(p['layout']['source'])
                    assert len(ids)==len(set(ids))
                    assert {l['source'] for l in p['layers']}==set(p['sources'])
                    if m!='unfiltered':
                        assert all(p[f]==base[k][f] for f in ('query','layout','sources','backdrop'))
                        assert len(p['layers'])==len(base[k]['layers'])
                        for a,b in zip(p['layers'],base[k]['layers']):
                            assert all(a[f]==b[f] for f in a if f not in ('x','y','extent','block','depth'))
                            if m in ('lit','cutwork'):assert a==b
                    if g=='focus':
                        assert [v['kind'] for v in p['layers'][:2]]==q['pair']
                        other=rows[f'{i^1:02d}-{j}']
                        assert [t['annotation'] for t in p['layers']]==[t['annotation'] for t in other['layers']]
                        assert all(p[f]==other[f] for f in ['backdrop','layout','sources'])
                        if m in ('separate','linked') or len(p['layers'])!=2:assert p['sha']==other['sha']
                        else:assert p['sha']!=other['sha']
                b=Path(g,m,k+'.png').read_bytes()
                assert b[16:24]==(1024).to_bytes(4,'big')*2 and sha(b)==p['sha']
                h[m][k]=[p['sha'],0]
    save(g+'_hashes',h)
    print(g,len(base)*len(h),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
