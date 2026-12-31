"""Render from a frozen prompt list using just the compact checkpoint and CPU."""
from motif import *
from plan import save,read,sha
from time import perf_counter
import resource,sys
def main(method):
    assert method in ('motif','mean','flat','continuous','shape','surface')
    db=model()
    out=Path('fresh',method)
    out.mkdir(parents=True,exist_ok=True)
    H={};T={};D={}
    for r in read('holdout'):
        for j,seed in enumerate(r['seeds']):
            k=f"{r['index']:02d}-{j}"
            start=perf_counter()
            plan=make_program(db,r['text'],seed)
            if method in ('shape','surface'):
                for p in plan['layers']:p[method]=[0.,0.,0.]
            data=encode(render(db,plan,method))
            (out/(k+'.png')).write_bytes(data)
            T[k]=[round(1000*(perf_counter()-start),3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,0]
            H[k]=[sha(data),0]
            D[k]=plan
        if r['index']%16==0:print(method,k,T[k][0],flush=True)
    save(method+'_hashes',H);save(method+'_time',T)
    if method=='motif':save('programs',D)
    print('COMPLETE',method,flush=True)
if __name__=='__main__':main(sys.argv[1])
