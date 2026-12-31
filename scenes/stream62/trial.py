"""Generate one image per prompt, seed and specified method. No evaluator inputs."""
from stream import *
from plan import read,save,sha
from time import perf_counter
import sys,resource
def trial(m):
    e=Stream(m)
    for g in ['fresh','focus']:
        dest=Path(g,m);dest.mkdir(parents=True,exist_ok=True)
        rows={}
        for i,q in enumerate(read('holdout' if g=='fresh' else g)):
            for j,s in enumerate(q['seeds']):
                k=f'{i:02d}-{j}'
                t=perf_counter()
                p=e.plan(q['text'],s)
                data=encode(e.render(p))
                (dest/(k+'.png')).write_bytes(data)
                ms=(perf_counter()-t)*1000
                fields='kind view donors images reflect strength turn extent tone mirror x y'.split()
                rows[k]=dict(sha=sha(data),seed=s,ms=round(ms,3),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         layers=[{f:u[f] for f in fields} for u in p['layers']],
                         links=p['links'],evidence=[u['evidence'] for u in p['layers'] if 'evidence' in u])
        save(g+'_'+m,rows)
        print(g,m,len(rows),'TRIAL',flush=True)
if __name__=='__main__':trial(sys.argv[1])