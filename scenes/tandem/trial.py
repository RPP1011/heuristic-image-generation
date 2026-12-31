"""Renderer gets text and seed. The manifest labels never enter the browser."""
from render import *
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import psutil,sys

def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total

def job(args):
    name,index,n=args
    focus=name=='focus'
    rows=read('focus.json' if focus else 'holdout.json')
    assert len(rows)==96
    modes=['tailor','apart','tandem'] if focus else ['tailor','tandem']
    hashes={m:{} for m in ['reference',*modes]}
    times={m:{} for m in hashes}
    traces={m:{} for m in modes}
    for m in hashes:Path(name,m).mkdir(exist_ok=True,parents=True)
    with browser() as page:
        for i in range(index,len(rows),n):
            p=rows[i]
            assert i==p['index']
            for j,seed in enumerate(p['seeds']):
                k=f'{i:02d}-{j}'
                first=None
                start=(i+j)%len(modes)
                for m in modes[start:]+modes[:start]:
                    t=perf_counter()
                    png,r,_=draw(page,p['text'],seed,m)
                    Path(name,m,k+'.png').write_bytes(png)
                    times[m][k]=[round(1000*(perf_counter()-t),3),memory(),0]
                    plan=r['plan']
                    panel=plan['tandem']
                    active=panel['active']
                    hashes[m][k]=[sha(png),int(active)]
                    actors=plan['tailor']['people']
                    record=traces[m][k]=dict(active=active,actors=[z['credit']['image_id'] for z in actors],
                        poses=[z['pose'] for z in actors],photos=[z['ordinal']['source'] for z in plan['objects'] if 'ordinal' in z])
                    if active:
                        assert len(actors)==1 and len(plan['objects'])==2
                        person=actors[0]
                        assert panel['photo']==plan['objects'][0]['ordinal']['source']
                        assert panel['source'] not in record['actors']+record['photos']
                        assert panel['person'] not in record['actors']+record['photos']
                        assert len(set(record['actors']+record['photos']))==2
                        record.update({a:panel[a] for a in ['query','source','unit','sign','mix','pos','slot']})
                        signature=[plan['background'],person['target'],person['aligned'],person['scale'],person['id'],
                                   panel['source'],panel['photo'],panel['slot'],panel['unit'],panel['sign'],plan['objects'][0]['scale']]
                        if first is None:first=signature
                        else:assert first==signature,(i,j,m)
                if not traces['tandem'][k]['active']:assert hashes['tandem'][k]==hashes['tailor'][k]
                if focus and i%2==1:assert hashes['tandem'][k]==hashes['apart'][k]
            if i%12==0:print(name,i,flush=True)
    return hashes,times,traces

def run(name):
    n=3 if name=='focus' else 1
    if n==1:results=[job((name,0,1))]
    else:
        with ProcessPoolExecutor(n) as pool:results=list(pool.map(job,[(name,i,n) for i in range(n)]))
    path=Path('focus.jsonl' if name=='focus' else 'reference.jsonl')
    if not path.exists() or len(path.read_text().splitlines())!=192:
        # Optional overlap in the focused study. Renderers never consume reference data.
        import time
        for _ in range(360):
            if path.exists() and len(path.read_text().splitlines())==192:break
            time.sleep(1)
    logs=[json.loads(s) for s in path.read_text().splitlines()]
    rows=read('focus.json' if name=='focus' else 'holdout.json')
    assert len(logs)==192
    for r,row in enumerate(logs):
        i,j=divmod(r,2)
        k=f'{i:02d}-{j}'
        assert row['index']==i and row['seed']==rows[i]['seeds'][j]
        assert row['sha']==sha(Path(name,'reference',k+'.png').read_bytes())
        results[0][0]['reference'][k]=[row['sha'],0]
        results[0][1]['reference'][k]=[round(row['seconds']*1000,3),row['rss_kb']*1024,row['peak_gpu']]
    for label,part in zip(['hashes','time','trace'],zip(*results)):
        out={m:{k:v for a in part for k,v in a[m].items()} for m in part[0]}
        assert all(len(v)==192 for v in out.values())
        write(name+'_'+label+'.json',out)
    print(name,'complete',flush=True)
if __name__=='__main__':run('focus' if '--focus' in sys.argv else 'fresh')
