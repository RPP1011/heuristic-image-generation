"""Generate once per prompt. Raster is an evaluation-only control."""
from relief import *
from plan import read,save,sha
from pathlib import Path
from time import perf_counter
import sys,resource

class Control(Engine):
    def __init__(self):
        super().__init__()
        from graft import Banks
        from splice import Atlas
        self.atlas=Banks(Atlas(),Atlas('regions.zip'))
    def render(self,p):
        from contrast import paint
        return render(None,p,'single',paint_object=lambda db,q,ink,style:paint(self.atlas,q,style))

def trial(group,method,E=None):
    if E is None:E=Control() if method=='raster' else Engine(method)
    orig=read('../contrast59/'+group+'_single')
    dest=Path(group,method);dest.mkdir(parents=True,exist_ok=True)
    rows={}
    for prompt in read('holdout' if group=='fresh' else group):
        for j,seed in enumerate(prompt['seeds']):
            k=f"{prompt['index']:02d}-{j}"
            t=perf_counter()
            plan=E.plan(prompt['text'],seed)
            data=encode(E.render(plan))
            (dest/(k+'.png')).write_bytes(data)
            ms=(perf_counter()-t)*1000
            row=orig[k]
            assert row['seed']==seed
            digest=sha(data)
            fields=('donors','images','kind','x','y','extent','mirror','turn','view','tone','reflect','share')
            layers=[{f:p[f] for f in fields} for p in plan['layers']]
            if not row['pose']:assert layers==[{f:p[f] for f in fields} for p in row['layers']]
            rows[k]=dict(sha=digest,ms=round(ms,3),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         pose_removed=row['pose'],legacy_match=row['sha']==digest if method=='raster' else None,seed=seed,layers=layers)
    save(group+'_'+method,rows)
    print(group,method,len(rows),'TRIAL')
if __name__=='__main__':
    for group in ['focus','fresh','natural']:trial(group,sys.argv[1])