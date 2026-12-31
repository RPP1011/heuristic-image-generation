"""Check the full paired experiment before any metric is computed."""
from plan import read,save,sha
from enact import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_atelier')
    pose=read(g+'_pose')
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
                    b=base[k]
                    assert all(v[s]==b[s] for s in ('proposal','field','setting','frame'))
                    assert len(v['layers'])==len(b['layers'])
                    if not v['changes']:assert v['sha']==b['sha']
                    for idx,(x,y) in enumerate(zip(v['layers'],b['layers'])):
                        assert all(x[a]==y[a] for a in ('kind','word','tone','donors','images'))
                        if 'figure' in y:assert x['figure']['palette']==y['figure']['palette']
                        else:assert x['fusion']==y['fusion']
                        if 'edge' not in v['changes']:
                            assert all(x[a]==y[a] for a in ('x','y','extent'))
                            if 'figure' not in y:assert x==y
                    if m=='enact':
                        assert v['changes']==dict(pose[k]['changes'],**layout[k]['changes'])
                        if 'actors' not in v['changes']:assert v['sha']==layout[k]['sha']
                        if 'edge' not in v['changes']:assert v['sha']==pose[k]['sha']
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
