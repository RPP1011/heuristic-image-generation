"""Independent timing and material records for a complete generation pass."""
from plan import save,read,sha
from paint import render,encode
from choose import database
from atlas import atlas
from parse import parse
from arrange import arrange,ARMS
from pathlib import Path
from time import perf_counter
import resource,sys
from complete import attach
def prepare(m):
    if m in ('infill','route','hybrid'):database()
    if m!='infill':atlas()
def draw(text,seed,m):
    if m not in ARMS:raise ValueError(m)
    if m in ('infill','route','hybrid'):
        explicit=any(q['word'] for q in parse(text)['targets']) if m!='infill' else True
        if explicit:
            p=arrange(database().plan(text,seed),'infill')
            attach(p,'infill')
            p['method']=m
            if m=='hybrid':p['atlas']=atlas().plan(text,seed,'atlas')
            return p
    mode=m if m in ('shuffled','lexical','visual') else 'atlas'
    return dict(method=m,text=text,seed=seed,atlas=atlas().plan(text,seed,mode),
                layers=[],sources=[],layout=None,backdrop=None,missed=[],query=None)
def trial(m,groups):
    prepare(m)
    for g in groups:
        ps=read(dict(fresh='holdout',confirm='confirm').get(g,g))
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
