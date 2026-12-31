"""One deterministic CPU draw per prompt and seed. No scoring or candidate reranking."""
from pivot import *
from free import program
from time import perf_counter
import resource,sys

def short(p):
    if p['kind']=='person' and 'person' in p:
        return {k:p[k] for k in ['kind','person','source','geometry','suit','rect','tone']}
    return {k:p[k] for k in ['kind','object','geometry','images','donors','share','fraction','slot','rect','tone','flip_surface'] if k in p}

def run(group,method):
    db=model();atlas=Atlas();W=None
    if method!='straight':W=Wardrobe();cases()
    places=Places() if method in ('context','wash') else None
    dest=Path(group,method);dest.mkdir(parents=True,exist_ok=True)
    output={}
    for r in read('holdout' if group=='fresh' else group):
        for j,seed in enumerate(r['seeds']):
            k=f"{r['index']:02d}-{j}"
            t=perf_counter()
            scene,pic=program(db,atlas,W,r['text'],seed,method,places)
            raw=encode(generate(atlas,W,scene,pic,places))
            (dest/(k+'.png')).write_bytes(raw)
            ms=1000*(perf_counter()-t)
            row=dict(seed=seed,sha=sha(raw),ms=round(ms,3),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                     kind=scene.get('role'),active=scene['active'],setting=scene['setting'],layers=[short(z) for z in scene['layers']])
            if row['active']:row.update(scale=scene['scale'],flip=scene['flip'],strength=scene['strength'],tags=scene['tags'])
            for f in ('borrowed','context','fit','center','snap'):
                if f in scene:row[f]=scene[f]
            output[k]=row
        if r['index']%24==0:print(group,method,k,round(ms),flush=True)
    save(group+'_'+method,output)
    save('extra/'+group+'_hashes',{method:{k:[v['sha'],0] for k,v in output.items()}})
    print(group,method,'done',len(output),sum(r['active'] for r in output.values()))
if __name__=='__main__':run(*sys.argv[1:])
