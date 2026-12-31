"""One CPU process per method. Include program creation, rendering and PNG write in latency."""
from compose import *
from press import outline_program,get_db,render_press
from time import perf_counter
import resource,sys

METHODS=['press','single','blend','straight','splice','words','stage']
def main(method):
    assert method in METHODS
    db=model()
    if method=='press':templates=get_db()
    else:atlas=Atlas()
    if method in ('words','stage'):lex()
    if method=='stage':layouts()
    out=Path('fresh',method)
    out.mkdir(parents=True,exist_ok=True)
    H={};T={};D={}
    for r in read('holdout'):
        for j,seed in enumerate(r['seeds']):
            k=f"{r['index']:02d}-{j}"
            start=perf_counter()
            if method=='press':
                scene=outline_program(templates,make_program(db,r['text'],seed))
                data=encode(render_press(db,templates,scene))
            else:
                scene=prepare(db,atlas,r['text'],seed,method in ('words','stage'),method=='stage')
                data=encode(picture(atlas,scene,'splice' if method in ('words','stage') else method))
            (out/(k+'.png')).write_bytes(data)
            T[k]=[round(1000*(perf_counter()-start),3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,0]
            H[k]=[sha(data),0]
            D[k]=scene
        if r['index']%24==0:print(method,k,T[k][0],flush=True)
    save(method+'_hashes',H);save(method+'_time',T)
    if method in ['splice','words','stage']:save(method+'_plans',D)
    print('COMPLETE',method,flush=True)
if __name__=='__main__':main(sys.argv[1])
