"""Post hoc factorial arm. Combine Straight foregrounds with the masked background generator."""
from surround import *
from trial import short
from time import perf_counter
import resource,shutil
def run(group):
    db=model();atlas=Atlas();places=Places()
    folder=Path('extra',group,'combined');folder.mkdir(exist_ok=True,parents=True)
    name='holdout' if group=='fresh' else group
    shutil.copyfile(name+'.json',folder.parents[1]/(name+'.json'))
    H={};T={}
    plain=read(group+'_straight')
    for r in read(name):
        for j,seed in enumerate(r['seeds']):
            k=f"{r['index']:02d}-{j}"
            t=perf_counter()
            scene=build(db,atlas,None,r['text'],seed,'straight')
            raw=encode(draw(places,atlas,None,scene))
            (folder/(k+'.png')).write_bytes(raw)
            elapsed=round(1000*(perf_counter()-t),3)
            assert plain[k]['layers']==[short(v) for v in scene['layers']]
            H[k]=[sha(raw),0]
            T[k]=dict(ms=elapsed,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      context=scene['context'])
        if r['index']%24==0:print(group,k,elapsed)
    save('extra/'+group+'_hashes',dict(combined=H))
    save('extra/'+group+'_trace',T)
if __name__=='__main__':
    run('natural')
    run('fresh')
    print('COMBINED')
