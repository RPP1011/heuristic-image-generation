"""Enforce matched programs, seed pairing, role separation and source-disjoint repair."""
from plan import read,save,sha
from arrange import ARMS
from learn import withheld
from pathlib import Path
import json
METHODS=ARMS+['reference']
def check(g):
    base=read(g+'_infill')
    alt=read(g+'_atlas')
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
                    explicit=any(t['word'] for t in base[k]['query']['targets'])
                    if g=='focus':assert not explicit
                    if m=='route':assert p['sha']==(base if explicit else alt)[k]['sha']
                    if m=='hybrid' and not explicit:assert p['sha']==alt[k]['sha']
                    if m in ('shuffled','atlas','lexical','visual') or (m!='infill' and not explicit):
                        assert not p['layers'] and not p['backdrop'] and not p['layout'] and not p['query']
                        assert p['atlas']['mode']==(m if m in ('shuffled','lexical','visual') else 'atlas')
                    else:
                        for field in ('layers','query','layout','backdrop','sources'):
                            assert p[field]==base[k][field]
                    if p.get('atlas'):
                        if m in ('route','hybrid'):assert p['atlas']==alt[k]['atlas']
                        ids=[v['id'] for v in p['atlas']['sources']]
                        assert len(ids)==len(set(ids))==5 and not any(withheld(i) for i in ids)
                        shares=p['stats']['tiles']
                        assert 0<min(shares)<=max(shares)<.56 and abs(sum(shares)-1)<1e-5
                b=Path(g,m,k+'.png').read_bytes()
                assert b[16:24]==(1024).to_bytes(4,'big')*2 and sha(b)==p['sha']
                h[m][k]=[p['sha'],0]
    save(g+'_hashes',h)
    print(g,len(base)*len(h),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('focus','natural','fresh'):check(g)
