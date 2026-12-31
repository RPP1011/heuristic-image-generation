"""Independent timing and material records for a complete generation pass."""
from plan import save,read,sha
from paint import render,encode
from choose import database
from arrange import arrange,ARMS
from pathlib import Path
from time import perf_counter
import resource,sys
from complete import attach
def draw(text,seed,m):
    p=arrange(database().plan(text,seed),m)
    attach(p,m)
    return p
def trial(m,groups):
    database()
    for g in groups:
        ps=read(dict(fresh='holdout',repeat87='../cutwork87/holdout',confirm='confirm').get(g,g))
        root=Path(g,m);root.mkdir(parents=True,exist_ok=True)
        rows={}
        for i,q in enumerate(ps):
            for j,seed in enumerate(q['seeds']):
                k=f'{i:02d}-{j}'
                t=perf_counter()
                p=draw(q['text'],seed,m)
                b=encode(render(p))
                (root/(k+'.png')).write_bytes(b)
                p.update(ms=round((perf_counter()-t)*1000,3),sha=sha(b),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                rows[k]=p
        save(g+'_'+m,rows)
        print(g,m,len(rows),'TRIAL',flush=True)
    assert not any(m in sys.modules for m in ('torch','open_clip','sklearn','diffusers'))
if __name__=='__main__':trial(sys.argv[1],sys.argv[2:] or ('focus','natural','fresh'))
