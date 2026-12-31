"""Repeat Cut with full timing and isolate seam mixing with a matched single-layout control."""
from cut import *
from time import perf_counter
import resource,shutil
def render(mode):
    assert mode in ('cut','solo')
    P=read('holdout')
    index=Index(read('bank'))
    cached={r['image'] for r in read('credits')}
    H={};T={};D={}
    dest=Path('solo/fresh/solo')
    dest.mkdir(exist_ok=True,parents=True)
    fixed=read('extra/fresh_hashes')['cut']
    for r in P:
        i=r['index']
        for j,seed in enumerate(r['seeds']):
            k=f'{i:02d}-{j}'
            start=perf_counter()
            slate=[v for v in index.rank(r['text']) if v['image'] in cached][:5]
            ids=[v['image'] for v in choose(slate,seed)]
            mixed,meta=find(ids,seed,r['text'])
            a,b=meta['left'],meta['right']
            chosen=min(a,b)
            # Preserve texture donors, palette settings, quantization, warp, and resolution.
            view=mixed if mode=='cut' else guide(image(ids[chosen]),256,seed)
            donors=[3-a-b,max(a,b)]
            out,levels=decode(view,[image(ids[q]) for q in donors],seed,color=.17)
            data=encode(out)
            path=dest/(k+'.png') if mode=='solo' else Path('timed.png')
            path.write_bytes(data)
            T[k]=[round(1000*(perf_counter()-start),3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,0]
            H[k]=[sha(data),0]
            if mode=='cut':assert H[k]==fixed[k],k
            D[k]=dict(ids=ids,anchor=chosen,textures=donors,levels=levels)
        if i%16==0:print(mode,i,T[k],flush=True)
    save(mode+'_timing',T)
    if mode=='solo':
        save('solo/fresh_hashes',{'solo':H})
        save('solo/solo_trace',D)
        for f in ['holdout.json','credits.json','fresh_targets.json','weave_trace.json','bag_trace.json','aesthetic.pth']:
            shutil.copyfile(f,Path('solo',f))
        if not Path('solo/cache').exists():Path('solo/cache').symlink_to('../cache',target_is_directory=True)
if __name__=='__main__':
    import sys
    database()
    render(sys.argv[1])
