"""Frozen follow-up. Test internal contour evidence separately from the exterior."""
from press import *
from plan import save,sha,read
from time import perf_counter
import resource,sys
def run(mode):
    assert mode in ['press','ink','rigid']
    db=model();archive=get_db()
    dest=Path('fresh',mode)
    dest.mkdir(exist_ok=True,parents=True)
    H={};T={};D={}
    for row in read('holdout'):
        for j,seed in enumerate(row['seeds']):
            k=f"{row['index']:02d}-{j}"
            start=perf_counter()
            plan=outline_program(archive,make_program(db,row['text'],seed))
            data=encode(render_press(db,archive,plan,mode))
            (dest/(k+'.png')).write_bytes(data)
            T[k]=[round(1000*(perf_counter()-start),3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,0]
            H[k]=[sha(data),0]
            D[k]=[dict(plate=p['plate'],source=p['source'],annotation=p['annotation'],phase=p['phase']) for p in plan['layers']]
        if row['index']%24==0:print(k,T[k][0],mode,flush=True)
    save(mode+'_hashes',H);save(mode+'_time',T)
    if mode=='press':save('plates',D)
    print('COMPLETE',mode,flush=True)
if __name__=='__main__':run(sys.argv[1])
