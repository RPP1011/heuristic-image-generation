"""Independent rendering process for the exploratory backdrop ablation."""
from surround import *
from trial import short
from time import perf_counter
import resource

def run(group):
    db=model();atlas=Atlas();W=Wardrobe();cases()
    places=Places()
    outputs={}
    for mode in ('context','bare'):
        Path(group,mode).mkdir(parents=True,exist_ok=True)
        outputs[mode]={}
    for r in read('holdout' if group=='fresh' else group):
        for j,seed in enumerate(r['seeds']):
            k=f"{r['index']:02d}-{j}"
            for method in outputs:
                t=perf_counter()
                scene=build(db,atlas,W,r['text'],seed,'stencil')
                raw=encode(draw(places,atlas,W,scene,method=='bare'))
                Path(group,method,k+'.png').write_bytes(raw)
                ms=1000*(perf_counter()-t)
                row=dict(seed=seed,sha=sha(raw),ms=round(ms,3),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                     kind=scene.get('role'),active=scene['active'],setting=scene['setting'],context=scene['context'],
                     layers=[short(z) for z in scene['layers']] if method=='context' else [])
                outputs[method][k]=row
            assert outputs['context'][k]['context']==outputs['bare'][k]['context']
        if r['index']%24==0:print(group,k,round(ms),flush=True)
    for method,output in outputs.items():save(group+'_'+method,output)
    print(group,'context done')
if __name__=='__main__':
    run('fresh')
    run('natural')
    print('CONTEXT')
