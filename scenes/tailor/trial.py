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
    modes=['perch','whole','tailor'] if focus else ['perch','tailor']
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
                    record=plan.pop('tailor')
                    people=record['people']
                    if first is None:first=plan
                    assert plan==first,(name,k,m)
                    hashes[m][k]=[sha(png),len(people)]
                    traces[m][k]=[dict(pose=z['pose'],id=z['id'],before=z['before'],after=z['after'],
                        group=z['group'],flip=z['flip'],swap=z['swap'],box=z['box'],
                        folded=z.get('folded',0),total=z.get('total',0),cropped=z.get('cropped',0)) for z in people]
                    shift=plan['integration']['fit']['translation']
                    def project(z,points):
                        return [[round((p[d]-z['center'][d])*z['scale']+z['xy'][d]+shift[d],3) for d in (0,1)] for p in points]
                    for z,short in zip(people,traces[m][k]):
                        assert not z.get('empty') and z['credit']['image_id']!=z['pose']
                        assert 0<=z['after']<10
                        if name=='focus' and m=='tailor':
                            short['goal']=project(z,z['target'])
                            short['projected']=project(z,z['aligned'])
                            short['unit']=z['unit']*z['scale']
                for m in modes:
                    assert [x['id'] for x in traces[m][k]]==[x['id'] for x in traces['perch'][k]]
                    if not traces['perch'][k]:assert hashes[m][k]==hashes['perch'][k]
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
