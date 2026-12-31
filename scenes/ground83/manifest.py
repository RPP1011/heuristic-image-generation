"""Check the full paired experiment before any metric is computed."""
from plan import read,save,sha
from ground import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_consensus')
    resolved=read(g+'_resolve')
    placed=read(g+'_place')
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
                    b=(placed if m=='ground' else resolved if m=='place' else base)[k]
                    if m!='resolve':
                        assert all(v[s]==b[s] for s in ('proposal','field','setting','frame','changes'))
                        assert len(v['layers'])==len(b['layers'])
                        for x,y in zip(v['layers'],b['layers']):
                            fields=['kind','word','tone','images','donors','figure','selection','fusion']
                            if m!='place':fields+=['x','y','extent','turn']
                            assert all(x.get(a)==y.get(a) for a in fields)
                    record=v['binding']
                    if m=='place' and record['action']=='unchanged':assert v['sha']==b['sha']
                    if m in ('clean','ground') and not record['mended']:assert v['sha']==b['sha']
                    if m=='resolve' and not (record['blocked'] or record['other']):assert v['sha']==b['sha']
                    if m in ('place','ground','resolve'):
                        assert set(v['proposal']['added']).isdisjoint(record['blocked']+record['other'])
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
