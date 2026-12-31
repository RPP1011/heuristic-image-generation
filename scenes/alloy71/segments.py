"""Paired groups defined by the common plans and requested labels, never by the scores."""
from report import interval,read
from plan import save
from manifest import METHODS
import numpy as np
def study(g):
    fresh=g=='fresh'
    ps=read('holdout' if fresh else g)
    rows=read(g+'_vista')
    scores={(r['method'],r['key']):r['rank']==1 for r in read(g+'_scores')}
    boxes=read(g+'_boxes')
    keys=sorted(rows)
    active={k for k in keys if any('figure' not in l for l in rows[k]['layers'])}
    targets=({i:list(w['wanted'].values()) for i,w in read('fresh_targets').items()} if fresh else
             {f"{r['index']:02d}":r['pair'] for r in ps})
    out={}
    def table(name,items,metric,stratify):
        if not items:return
        x={m:np.array([metric(m,k) for k in items],int) for m in METHODS}
        clusters=np.array([int(k[0][:2]) for k in items])
        pairs={}
        for a,b in [('alloy','vista'),('alloy','solo'),('alloy','mean'),('joint','alloy'),('frame','solo'),('joint','frame'),('joint','vista')]:
            pairs[a+'_minus_'+b]=interval(x[a]-x[b],clusters,stratify,48 if fresh else 24)
        out[name]=dict(n=len(items),counts={m:int(v.sum()) for m,v in x.items()},paired=pairs)
    for name,group in [('props',active),('no_props',set(keys)-active)]:
        table(name,[(k,) for k in sorted(group)],lambda m,r:scores[m,r[0]],True)
    framing=read(g+'_joint')
    moved=[(k,) for k,r in framing.items() if r['frame'] and r['frame']['candidate']]
    fitted=[(k,) for k,r in framing.items() if r['frame'] and r['frame']['blend']]
    table('moved',moved,lambda m,r:scores[m,r[0]],True)
    table('fitted',fitted,lambda m,r:scores[m,r[0]],True)
    if not fresh:
        geometry=read('pairs')
        ks=sorted(k for k in keys if 'planned' in geometry['joint'][k])
        error={m:np.array([geometry[m][k]['planned']['error'] for k in ks]) for m in ('joint','alloy')}
        out['placement']=dict(n=len(ks),means={m:round(float(v.mean()),5) for m,v in error.items()},
           paired=interval(error['joint']-error['alloy'],np.array([int(k[:2]) for k in ks]),True,24))
    for person in (False,True):
        items=[(k,c) for k in keys for c in targets.get(k[:2],[]) if (c=='person')==person]
        def present(m,r):return boxes[m+'/'+r[0]][r[1]][0]>=.5
        table('person' if person else 'other',items,present,not fresh)
        if not person:
            matched=[(k,c) for k,c in items if any(l['kind']==c and 'figure' not in l for l in rows[k]['layers'])]
            table('drawn',matched,present,not fresh)
    return out
if __name__=='__main__':save('segments',{g:study(g) for g in ['fresh','natural']})
