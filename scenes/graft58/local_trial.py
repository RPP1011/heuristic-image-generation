"""Render exactly one 1024 px output per prompt and seed, without external scores."""
from graft import *
from slot import Local
from motif import encode
from time import perf_counter
import sys,resource
def run(group,method):
    E=Local()
    dest=Path(group,method);dest.mkdir(parents=True,exist_ok=True)
    out={}
    for p in read('holdout' if group=='fresh' else group):
        for j,seed in enumerate(p['seeds']):
            key=f"{p['index']:02d}-{j}"
            start=perf_counter()
            a,pic=E.plan(p['text'],seed)
            rgb=E.render(a,pic)
            raw=encode(rgb)
            (dest/(key+'.png')).write_bytes(raw)
            took=(perf_counter()-start)*1000
            keep=['kind','images','source','person','geometry','rect','x','y','extent','donors','share','fraction','tone','view','turn','mirror','ratio']
            layers=[{k:v[k] for k in keep if k in v} for v in a['layers']]
            out[key]=dict(seed=seed,sha=sha(raw),ms=round(took,3),
                   rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,setting=a['setting'],
                   layers=layers,links=a['links'],pose=a['active'])
        if p['index']%32==0:print(group,method,key,round(took),flush=True)
    save(group+'_'+method,out)
    save('control/focus_hashes',{'local':{k:[v['sha'],0] for k,v in out.items()}})
    print('DONE',group,method,len(out),sum(bool(v['links']) for v in out.values()))
if __name__=='__main__':run('focus','local')
