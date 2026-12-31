"""Single-worker warm latency, every fourth broad prompt, first seed. Includes PNG and write."""
from time import perf_counter
from plan import sha,read,save
from constellation import Constellation
from stream import encode
from pathlib import Path
import resource,sys,tempfile,numpy as np
m=sys.argv[1]
ps=read('holdout')
t=perf_counter()
e=Constellation(m)
init=perf_counter()-t
def generate(p):return encode(e.render(e.plan(p['text'],p['seeds'][0])))
generate(ps[-1])
rows=read('fresh_'+m)
measured={}
with tempfile.TemporaryDirectory(dir='.') as d:
    for p in ps[::4]:
        k=f"{p['index']:02d}-0"
        t=perf_counter()
        b=generate(p)
        (Path(d)/(k+'.png')).write_bytes(b)
        measured[k]=round((perf_counter()-t)*1000,3)
        assert sha(b)==rows[k]['sha']
out=dict(ms=measured,init=init,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
         median_p95=np.percentile(list(measured.values()),[50,95]).round(3).tolist())
save('latency_'+m,out)
print(m,out['median_p95'])
