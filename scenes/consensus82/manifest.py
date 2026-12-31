"""Check the full paired experiment before any metric is computed."""
from plan import read,save,sha
from consensus import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_enact')
    ranked=read(g+'_ranked')
    anchor=read(g+'_anchor')
    h={}
    for m in METHODS:
        if m=='reference':
            lines=Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()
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
                    b=base[k]
                    assert all(v[s]==b[s] for s in ('proposal','field','setting','frame'))
                    assert len(v['layers'])==len(b['layers'])
                    assert v['changes']==b['changes']
                    for idx,(x,y) in enumerate(zip(v['layers'],b['layers'])):
                        assert all(x[a]==y[a] for a in ('kind','word','tone','x','y','extent'))
                        if 'figure' in y:
                            assert x==y
                            continue
                        assert x['fusion']['rule']==('anchor' if m in ('anchor','consensus') else 'alloy')
                        assert x['fusion']['share']==y['fusion']['share']
                        if m=='anchor':assert x['donors']==y['donors']
                        if m=='consensus':
                            r=ranked[k]['layers'][idx]
                            assert x['fusion']==anchor[k]['layers'][idx]['fusion']
                            assert all(x.get(f)==r.get(f) for f in ('donors','images','reflect','source_ratios','selection'))
                        if 'selection' in x:
                            assert x['selection']['previous']==y['donors'] and len(set(x['images']))==2
                    if all('figure' in x for x in b['layers']):assert v['sha']==b['sha']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
