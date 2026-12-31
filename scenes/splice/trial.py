"""Final trial. The renderer only receives text, seed and appearance policy."""
from pathlib import Path
import json,sys
from render import read,write,sha,browser,draw
import psutil
MODES=['chroma','straight','splice','triple']
def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total


from time import perf_counter

def trial():
    prompts=read('holdout.json')
    log=list(map(json.loads,Path('reference.jsonl').read_text().splitlines()))
    assert len(log)==192
    out=Path('fresh')
    hashes={m:{} for m in ['reference',*MODES]}
    trace={}
    times={m:{} for m in hashes}
    for m in hashes:(out/m).mkdir(exist_ok=True,parents=True)
    with browser() as page:
        for p in prompts:
            i=p['index']
            for j,seed in enumerate(p['seeds']):
                key=f'{i:02d}-{j}'
                ref=log[2*i+j]
                assert ref['seed']==seed and ref['index']==i
                assert ref['sha']==sha((out/'reference'/(key+'.png')).read_bytes())
                hashes['reference'][key]=[ref['sha'],0]
                times['reference'][key]=[round(1000*ref['seconds'],3),ref['rss_kb']*1024,ref['peak_gpu']]
                plans=[]
                t=(2*i+j)%4
                for m in MODES[t:]+MODES[:t]:
                    start=perf_counter()
                    png,r,_=draw(page,p['text'],seed,m)
                    (out/m/(key+'.png')).write_bytes(png)
                    times[m][key]=[round(1000*(perf_counter()-start),3),memory(),0]
                    plan=r['plan']
                    n=sum('ordinal' in o for o in plan['objects'])
                    if m=='splice':
                        trace[key]=[[o['category'],o['photo']['view'],o['ordinal']['index']] for o in plan['objects'] if 'ordinal' in o]
                    hashes[m][key]=[sha(png),n]
                    plans.append((plan['background'],plan['integration']['fit'],
                                  [{k:v for k,v in o.items() if k!='ordinal'} for o in plan['objects']]))
                assert all(p==plans[0] for p in plans)
                if not hashes['chroma'][key][1]:assert len({hashes[m][key][0] for m in MODES})==1
            if i%12==0:print('trial',i,flush=True)
    write('trace.json',trace)
    write('fresh_hashes.json',hashes)
    write('fresh_time.json',times)
if __name__=='__main__':trial()
