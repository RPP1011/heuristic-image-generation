"""Check the full paired experiment before any metric is computed."""
from plan import read,save,sha
from relay import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_ground')
    matched=read(g+'_folio');paired=read(g+'_paired');aligned=read(g+'_aligned')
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
                    b=(base if m=='ground' else matched)[k];v84=v['backdrop']
                    assert all(v[f]==b[f] for f in ('proposal','field','setting','frame','changes','binding','backdrop'))
                    assert len(v['layers'])==len(b['layers'])
                    used=set()
                    for idx,(x,y) in enumerate(zip(v['layers'],b['layers'])):
                        assert all(x.get(f)==y.get(f) for f in ('kind','word','tone','images','donors','selection','fusion'))
                        used.update(x['images'])
                        a=x.get('figure',{})
                        used.update(a.get('images',[]))
                        used.update(t['image'] for t in a.get('patterns',[]))
                        if m=='pose':
                            assert all(x[f]==y[f] for f in ('x','y','extent'))
                        if m in ('aligned','relay'):
                            ref=paired[k]['layers'][idx]
                            assert x['extent']==ref['extent']
                            assert x.get('figure')==ref.get('figure')
                            if m=='aligned':assert x['x']==ref['x'] and x['y']==ref['y']
                        if m=='relay':
                            assert x.get('transform86')==aligned[k]['layers'][idx].get('transform86')
                    if v84:
                        ids={r['id'] for r in v84['sources']}
                        assert len(ids)==2 and ids.isdisjoint(used) and 'stats' in v84
                    if m not in ('ground','folio'):
                        if not v['links86']:assert v['sha']==b['sha']
                        assert [q['source'] for q in v['links86']]==[q['source'] for q in paired[k]['links86']]
                        for q in v['links86']:
                            assert q['source'][0] not in {u for l in b['layers'] for u in l['images']}
                            assert q['source'][0] not in ids
                            assert 'figure' in v['layers'][q['actor']] and 'figure' not in v['layers'][q['prop']]
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
