"""Post-hoc check of how object size and visibility covary with detector hits."""
from plan import read,save
import numpy as np

def run(g):
    a,b=read(g+'_vista'),read(g+'_guard')
    detector=read(g+'_boxes')
    groups={}
    for k,row in b.items():
        if not row['layout'] or 'guard/'+k not in detector:continue
        for label,(score,_) in detector['guard/'+k].items():
            idx=[j for j,l in enumerate(row['layers']) if l['kind']==label]
            if len(idx)!=1:continue
            j=idx[0];new=row['layers'][j];old=a[k]['layers'][j]
            factor=new['extent']/old['extent']
            hit=score>=.5;previous=detector['vista/'+k][label][0]>=.5
            item=dict(key=k,kind=label,ratio=round(factor,4),old=previous,new=hit)
            size='smaller' if factor<.75 else 'larger' if factor>1.25 else 'similar'
            groups.setdefault(size,[]).append(item)
    return {name:dict(n=len(v),vista=sum(t['old'] for t in v),guard=sum(t['new'] for t in v),
                      gained=sum(t['new'] and not t['old'] for t in v),
                      lost=sum(t['old'] and not t['new'] for t in v),items=v)
            for name,v in groups.items()}
if __name__=='__main__':save('visibility',{g:run(g) for g in ['fresh','natural','focus']})
