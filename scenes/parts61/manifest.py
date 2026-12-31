from parts import *
from plan import read,save,sha
def check(g):
    qs=read('holdout' if g=='fresh' else g)
    base=read(g+'_intact')
    h={}
    for m in ARMS:
        rows=read(g+'_'+m)
        assert len(rows)==len(qs)*2
        h[m]={}
        for i,q in enumerate(qs):
            for j,s in enumerate(q['seeds']):
                k=f'{i:02d}-{j}'
                r=rows[k]
                assert r['seed']==s and r['layers']==base[k]['layers']
                for p in r['layers']:
                    assert len(set(p['images']))==len(set(p['donors']))==2
                    assert sorted(p['match'])==sorted(p['learned'])==sorted(p['wrong'])==list(range(4))
                    assert all(a!=b for a,b in zip(p['match'],p['wrong']))
                    assert .12<=p['area']<=.43
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==r['sha']
                h[m][k]=[r['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED')
if __name__=='__main__':
    for g in ['fresh','focus','natural']:check(g)