"""Render all rows, retaining the actor and prop decisions. Generation never reads scores."""
from pathlib import Path
from time import perf_counter
from plan import read,save,sha
from gesture import Gesture,ARMS
from stream import encode
import resource,sys

def trial(method):
    if method=='bundle':
        from bundle import Bundle
        e=Bundle()
    else:e=Gesture(method)
    for g in ['natural','fresh']:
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
                    layers.append(q)
                rows[k]=dict(sha=sha(b),seed=seed,ms=round(ms,3),
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,layers=layers)
        save(g+'_'+method,rows)
        print(g,method,len(rows),'TRIAL',flush=True)
if __name__=='__main__':trial(sys.argv[1])