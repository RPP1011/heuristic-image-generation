"""Fixed study on 96 prompts. Cold downloads are timed separately from warm generation."""
from weave import *
from time import perf_counter
import sys,resource
from concurrent.futures import ProcessPoolExecutor

def run(m,worker=0,stride=1):
    dest=Path('fresh',m)
    dest.mkdir(exist_ok=True,parents=True)
    H={};T={};D={}
    picks=read('picks')
    credits={v['image']:v for v in read('credits')}
    for v in credits.values():assert sha(filename(v['image']).read_bytes())==v['sha256']
    # Recompute ranks for each query from text. Only the set of cached, credited IDs is frozen.
    ranker=Index(read('bank')) if stride==1 else None
    policy='bag' if m=='bag' else 'phrase'
    for row in read('holdout')[worker::stride]:
        i=row['index']
        for j,seed in enumerate(row['seeds']):
            k=f'{i:02d}-{j}'
            start=perf_counter()
            if ranker:
                pool=[p for p in ranker.rank(row['text'],policy=='phrase') if p['image'] in credits][:5]
                assert pool==picks[i][policy],(i,pool,picks[i][policy])
            else:pool=picks[i][policy]
            chosen=choose(pool,seed)
            ids=[e['image'] for e in chosen]
            info=[]
            if m=='retrieval':a=zoom(image(ids[0]),1024)
            elif m=='guide':
                g=guide(image(ids[0]),128,seed)
                a=zoom(palette(g,[image(x) for x in ids[1:]],.32),1024)
            elif m=='relay':
                from relay import compose
                a,info=compose(ids,seed,row['text'])
            else:
                assert m in ('weave','small','bag')
                a,info=synthesize(ids,seed,32 if m=='small' else 128)
            data=encode(a)
            (dest/(k+'.png')).write_bytes(data)
            T[k]=[round((perf_counter()-start)*1000,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,0]
            H[k]=[sha(data),0]
            D[k]=dict(ids=ids,levels=info)
        if i%12==0:print(m,i,T[k],flush=True)
    return H,T,D

def render(m,workers):
    if workers==1:rows=[run(m)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows=list(pool.map(run,[m]*workers,range(workers),[workers]*workers))
    for name,v in zip(['hashes','time','trace'],zip(*rows)):
        joined={k:r for part in v for k,r in part.items()}
        assert len(joined)==192
        save(m+'_'+name,joined)
    print('finished',m,flush=True)

METHODS=['tandem','bag','weave','small','guide','retrieval','relay','reference']
def combine():
    rows=read('holdout')
    H={};T={}
    for m in METHODS[:-1]:
        H[m]=read(m+'_hashes')
        T[m]=read(m+'_time')
    H['reference']={};T['reference']={}
    ref=[json.loads(x) for x in Path('reference.jsonl').read_text().splitlines()]
    assert len(ref)==192
    for a,r in enumerate(ref):
        i,j=divmod(a,2)
        k=f'{i:02d}-{j}'
        assert r['index']==i and r['seed']==rows[i]['seeds'][j]
        H['reference'][k]=[r['sha'],0]
        T['reference'][k]=[round(r['seconds']*1000,3),r['rss_kb']*1024,r['peak_gpu']]
    for m in METHODS:
        assert len(H[m])==len(T[m])==192
        for k,h in H[m].items():assert sha(Path('fresh',m,k+'.png').read_bytes())==h[0]
    save('fresh_hashes',H)
    save('fresh_time',T)
    for m in ['guide','retrieval','small','relay']:
        assert {k:r['ids'] for k,r in read(m+'_trace').items()}=={k:r['ids'] for k,r in read('weave_trace').items()}
    print('checked',len(METHODS)*192)
if __name__=='__main__':
    if sys.argv[1]=='join':combine()
    else:render(sys.argv[1],int(sys.argv[2]))
