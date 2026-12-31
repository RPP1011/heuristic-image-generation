"""Check pairings before evaluation. Write hash files in the existing scorer format."""
from pathlib import Path
from scope import ARMS
from plan import read,save,sha
import json,sys
def verify(g):
    ps=read('holdout' if g=='fresh' else g)
    controls=read(g+'_bound')
    h={}
    for m in [*ARMS]+(['reference'] if g=='contrast' else []):
        if m=='reference':
            data=[json.loads(x) for x in Path('contrast.jsonl').read_text().splitlines()]
            rows={f'{n//2:02d}-{n%2}':v for n,v in enumerate(data)}
        else:rows=read(g+'_'+m)
        h[m]={}
        assert len(rows)==len(ps)*2
        for i,p in enumerate(ps):
            for j,s in enumerate(p['seeds']):
                k=f'{i:02d}-{j}';r=rows[k]
                assert s==r['seed']
                if m=='reference':assert i==r['index']
                if m=='link':
                    def ids(z):return [(q['kind'],q['tone'],q['donors'],q['reflect']) for q in z['layers']]
                    assert ids(r)==ids(controls[k]) and r['evidence']==controls[k]['evidence']
                    if not r['operator']:assert r['sha']==controls[k]['sha']
                b=Path(g,m,k+'.png').read_bytes()
                assert b[16:24]==(1024).to_bytes(4,'big')*2 and sha(b)==r['sha']
                h[m][k]=[r['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*2*len(ps),'VERIFIED',flush=True)
if __name__=='__main__':verify(sys.argv[1])