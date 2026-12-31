"""Sequential, balanced trial with no labels provided to the renderer."""
from render import *
import psutil
from time import perf_counter

def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total



def run(page,pair,natural):
    rows=read('natural.json' if natural else 'pairs.json' if pair else 'holdout.json')
    ref=Path('natural.jsonl' if natural else 'paired.jsonl' if pair else 'reference.jsonl')
    records=[json.loads(s) for s in ref.read_text().splitlines()]
    assert len(records)==len(rows)*2
    name='natural' if natural else 'paired' if pair else 'fresh'
    modes=['off','box','perch'] if pair else ['off','perch']
    hashes={m:{} for m in ['reference',*modes]}
    times={m:{} for m in hashes}
    traces={m:{} for m in modes}
    for m in hashes:Path(name,m).mkdir(exist_ok=True,parents=True)
    for i,p in enumerate(rows):
        assert i==p['index']
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            row=records[2*i+j]
            assert row['index']==i and row['seed']==seed
            assert row['sha']==sha(Path(name,'reference',k+'.png').read_bytes())
            hashes['reference'][k]=[row['sha'],0]
            times['reference'][k]=[round(row['seconds']*1000,3),row['rss_kb']*1024,row['peak_gpu']]
            start_at=(i+j)%len(modes)
            first=None
            for m in modes[start_at:]+modes[:start_at]:
                t=perf_counter()
                png,r,_=draw(page,p['text'],seed,m)
                Path(name,m,k+'.png').write_bytes(png)
                times[m][k]=[round(1000*(perf_counter()-t),3),memory(),0]
                plan=r['plan']
                rel=plan['perch']
                raw=[plan['objects'],plan['background']]
                if first is None:first=raw
                assert first==raw
                hashes[m][k]=[sha(png),int(rel['active'])]
                if pair or natural or rel['active']:
                    traces[m][k]=dict(names=[o.get('category') for o in plan['objects']],
                        boxes=[v.get('newBox',v['box']) for v in plan['integration'].get('layers',[])],
                        offset=plan['integration'].get('fit',{}).get('translation',[0,0]),
                        binding={a:rel[a] for a in ['a','b','kind','ratio','prior'] if a in rel},
                        contacts=len(rel.get('contact',[])))
            if not hashes['perch'][k][1]:assert len({hashes[m][k][0] for m in modes})==1
        if i%10==0:print(name,i,flush=True)
    for f,v in [('hashes',hashes),('time',times),('trace',traces)]:write(name+'_'+f+'.json',v)
    print(name,'complete',flush=True)

if __name__=='__main__':
    import sys
    with browser() as page:
        run(page,'--pairs' in sys.argv,'--natural' in sys.argv)
