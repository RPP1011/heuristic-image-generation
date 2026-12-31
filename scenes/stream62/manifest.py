"""Verify generation records and all paired controls before scoring."""
from stream import *
from plan import read,save,sha
def check(g):
    qs=read('holdout' if g=='fresh' else g)
    base=read(g+'_intact')
    selected=read(g+'_selected')
    H={}
    def geom(row):
        return [[l[f] for f in 'kind tone x y extent turn mirror'.split()] for l in row['layers']]
    train={v['image'] for v in read('sources')+read('extra_sources')}
    assert not train&{p.get('image') for p in qs}
    for m in [*ARMS,'reference']:
        if m=='reference':
            logs=Path('reference.jsonl' if g=='fresh' else 'focus.jsonl').read_text().splitlines()
            rows={f'{n//2:02d}-{n%2}':json.loads(r) for n,r in enumerate(logs)}
        else:rows=read(g+'_'+m)
        assert len(rows)==len(qs)*2
        H[m]={}
        for i,q in enumerate(qs):
            for j,s in enumerate(q['seeds']):
                k=f'{i:02d}-{j}';v=rows[k]
                assert v['seed']==s
                if m=='reference':assert v['index']==i
                else:
                    assert geom(v)==geom(base[k]) and v['links']==base[k]['links']
                    if m in ('selected','guided','stage'):
                        assert v['layers']==selected[k]['layers'] and v['evidence']==selected[k]['evidence']
                    elif m!='quality':assert v['layers']==base[k]['layers']
                    for p in v['layers']:
                        assert len(set(p['images']))==2 and set(p['images'])<=train
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                H[m][k]=[v['sha'],0]
    save(g+'_hashes',H)
    print(g,len(H)*len(base),'VERIFIED')
if __name__=='__main__':
    for g in ('fresh','focus'):check(g)