"""Batch-one replay with the local offline browser. Include PNG and program transfer."""
import psutil,numpy as np
from render import browser,draw,sha,read,write,ROOT

def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total

def report():
    for m,items in read('timings.json').items():
        assert len(items)==192
        print(m,'p50/p95 ms',np.round(np.percentile([r[0] for r in items.values()],[50,95]),2),
              'sampled RSS GB',round(max(r[1] for r in items.values())/1e9,3))

def measure():
    hashes=read('hashes.json')
    times={m:{} for m in ('anchor','clarity')}
    with browser() as page:
        for p in read(ROOT/'prompts.json'):
            i=p['index']
            for j,seed in enumerate(p['seeds']):
                key=f'{i:02d}-{j}'
                order=list(times)
                if (j+i)%2:order.reverse()
                for m in order:
                    png,rec,ms=draw(page,p['text'],seed,m)
                    assert sha(png)==hashes[m][key][0],(m,key)
                    times[m][key]=[round(ms,3),memory()]
            if i%16==0:print(i,flush=True)
    write('timings.json',times)
    report()
if __name__=='__main__':
    import sys
    if '--report' in sys.argv:report()
    else:measure()
