"""Check all images and isolate per-stage changes before neural evaluation."""
from plan import read,save,sha
from pathlib import Path
import json,numpy as np
METHODS=['space','idle','gesture','joint','reach','bundle','reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_space')
    neutral=read(g+'_gesture')
    joint=read(g+'_joint')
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
                    def data(row,fields):return [[l[f] for f in fields.split()] for l in row['layers']]
                    assert data(v,'kind donors images tone')==data(base[k],'kind donors images tone')
                    if m in ('idle','gesture'):assert data(v,'x y extent')==data(base[k],'x y extent')
                    if m=='reach':assert data(v,'x y extent')==data(joint[k],'x y extent')
                    used={z for l in v['layers'] for z in l['images']}
                    for n,l in enumerate(v['layers']):
                        r=l.get('figure')
                        if not r:continue
                        assert not set(r['images'])&used
                        used.update(r['images'])
                        if m!='idle':
                            t=neutral[k]['layers'][n]['figure']
                            assert t['images']==r['images'] and t['mix']==r['mix']
                        if m=='reach' and 'ik' in r:
                            ik=r['ik']
                            a,b=[np.array(z)[ik['chain']] for z in (ik['rest'],r['xy'])]
                            assert np.max(np.abs(np.linalg.norm(np.diff(a,axis=0),axis=1)-np.linalg.norm(np.diff(b,axis=0),axis=1)))<.001
                            assert ik['after']<=ik['before']+.001
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)