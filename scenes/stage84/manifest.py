"""Check the full paired experiment before any metric is computed."""
from plan import read,save,sha
from stage84 import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_ground')
    matched=read(g+'_backdrop')
    layout=read(g+'_layout')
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
                    b=base[k];v84=v['backdrop']
                    assert all(v[s]==b[s] for s in ('proposal','field','setting','frame','changes','binding'))
                    assert len(v['layers'])==len(b['layers'])
                    used=set()
                    for x,y in zip(v['layers'],b['layers']):
                        fields=['kind','word','tone','images','donors','selection','fusion']
                        if m not in ('layout','stage'):fields+=['x','y','extent','turn','figure','alpha']
                        assert all(x.get(a)==y.get(a) for a in fields)
                        used.update(x['images'])
                        f=x.get('figure',{})
                        used.update(f.get('images',[]))
                        used.update(r['image'] for r in f.get('patterns',[]))
                    if v84:
                        ids={r['id'] for r in v84['sources']}
                        assert len(ids)==4 and ids.isdisjoint(used) and 'stats' in v84
                        if m!='shuffled':assert v84['sources']==matched[k]['backdrop']['sources']
                        if m=='stage':assert v['layers']==layout[k]['layers']
                        if m=='layout' and 'placement' not in v84:assert v['sha']==matched[k]['sha']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
