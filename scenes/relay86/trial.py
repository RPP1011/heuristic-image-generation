"""Render every prompt and record scene decisions before any evaluation."""
from pathlib import Path
from time import perf_counter
from plan import read,save,sha
from relay import engine
from stream import encode
import resource,sys

def trial(method):
    e=engine(method)
    for g in ['focus','natural','fresh']:
        out=Path(g,method);out.mkdir(parents=True,exist_ok=True)
        rows={}
        for i,row in enumerate(read('holdout' if g=='fresh' else g)):
            for j,seed in enumerate(row['seeds']):
                k=f'{i:02d}-{j}'
                start=perf_counter()
                p=e.plan(row['text'],seed)
                b=encode(e.render(p))
                (out/(k+'.png')).write_bytes(b)
                ms=(perf_counter()-start)*1000
                layers=[]
                for l in p['layers']:
                    q={f:l[f] for f in ['kind','x','y','extent','images','donors','word','tone']}
                    if 'figure' in l:q['figure']=l['figure']
                    else:q['alpha']=l['alpha71']
                    for a in ('ratio','mirror','turn','quarter','strength'):
                        if a in l:q[a]=l[a]
                    if 'fusion' in l:q['fusion']=l['fusion']
                    for a in ('transform86','light85','reflect','selection','source_ratios','grain_seed','view'):
                        if a in l:q[a]=l[a]
                    layers.append(q)
                field={}
                if 'field' in p:
                    import numpy as np
                    r=p['field']
                    grid=np.array(r['grid'],np.uint8)
                    field={name:value for name,value in r.items() if name not in ['grid','materials']}
                    field['digest']=sha(grid.tobytes())
                    field['area']={name:round(float((grid==int(n)).mean()),5) for n,name in r['labels'].items()}

                rows[k]=dict(links86=p.get('links86',[]),backdrop=p.get('backdrop'),binding=p['binding'],changes=p['changes81'],proposal=p.get('proposal'),frame=p.get('framing'),field=field,setting=p['setting'],sha=sha(b),seed=seed,ms=round(ms,3),
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,layers=layers)
        save(g+'_'+method,rows)
        print(g,method,len(rows),'TRIAL',flush=True)
if __name__=='__main__':trial(sys.argv[1])