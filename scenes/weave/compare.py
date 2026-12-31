"""Follow-up experiment on the same prompts. The eight earlier runs stay frozen."""
from cut import *
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import shutil
def work(w):
    H={};D={}
    for p in read('holdout')[w::4]:
        i=p['index']
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            ids=[v['image'] for v in choose(read('picks')[i]['phrase'],seed)]
            im,trace=cut(ids,seed,p['text'])
            assert .25<=trace[0]['area']<=.75
            raw=encode(im)
            Path('extra/fresh/cut',k+'.png').write_bytes(raw)
            D[k]=dict(ids=ids,levels=trace)
            H[k]=[sha(raw),0]
        if i%12==0:print(i,flush=True)
    return H,D
def main():
    root=Path('extra')
    (root/'fresh/cut').mkdir(exist_ok=True,parents=True)
    for f in ['holdout.json','fresh_targets.json','aesthetic.pth','credits.json','weave_trace.json','bag_trace.json']:
        shutil.copyfile(f,root/f)
    if not (root/'cache').exists():(root/'cache').symlink_to('../cache',target_is_directory=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(work,range(4)))
    H={k:v for r,d in rows for k,v in r.items()}
    D={k:v for r,d in rows for k,v in d.items()}
    assert len(D)==len(H)==192
    assert all(read('weave_trace')[k]['ids']==d['ids'] for k,d in D.items())
    save('extra/fresh_hashes',{'cut':H})
    save('extra/cut_trace',D)
    print('DONE')
if __name__=='__main__':main()
