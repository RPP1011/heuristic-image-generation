"""Check the full paired experiment before any metric is computed."""
from plan import read,save,sha
from folio import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_ground')
    matched=read(g+'_region');cast=read(g+'_cast')
    layout=read(g+'_fitted')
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
                    b=(base if m in ('ground','stage') else cast)[k];v84=v['backdrop']
                    assert all(v[s]==b[s] for s in ('proposal','field','setting','frame','changes','binding'))
                    assert len(v['layers'])==len(b['layers'])
                    used=set()
                    for x,y in zip(v['layers'],b['layers']):
                        fields=['kind','word','tone','images','donors','selection','fusion']
                        if m not in ('fitted','folio','stage'):fields+=['x','y','extent','turn','figure','alpha']
                        assert all(x.get(a)==y.get(a) for a in fields)
                        used.update(x['images'])
                        f=x.get('figure',{})
                        used.update(f.get('images',[]))
                        used.update(r['image'] for r in f.get('patterns',[]))
                    if v84:
                        ids={r['id'] for r in v84['sources']}
                        assert len(ids)==(4 if m=='stage' else 2) and ids.isdisjoint(used) and 'stats' in v84
                        if m!='stage':
                            for f in ['sources','slots','offset','stats']:assert v84[f]==matched[k]['backdrop'][f]
                            for s in v84['slots']:
                                from ground import canonical
                                assert s['kind']==canonical(v['layers'][s['layer']]['kind'])
                            if m=='folio':
                                for l,r in zip(v['layers'],layout[k]['layers']):
                                    assert all(l[f]==r[f] for f in ['x','y','extent'])
                                    if 'figure' in l:assert l['figure']['xy']==r['figure']['xy']
                            if m=='fitted' and not v84['slots']:assert v['sha']==matched[k]['sha']
                    else:assert m in ('ground','cast')
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
