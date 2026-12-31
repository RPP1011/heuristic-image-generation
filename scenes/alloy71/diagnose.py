"""Audit consecutive composition tests and the ceiling of surface-only changes."""
from plan import read,save
from pair import feature,box,score
from report import interval
import numpy as np

def study():
    rows=read('natural')
    geom=read('pairs')
    keys=sorted(geom['joint'])
    boxes=read('order/natural_boxes')
    geom['depth']={}
    for k in keys:
        p=rows[int(k[:2])]
        b=[boxes['depth/'+k][c] for c in p['pair']]
        geom['depth'][k]={}
        if min(r[0] for r in b)>=.5:
            gold=feature(*map(box,p['boxes']))
            geom['depth'][k]['detected']=score(feature(*(box(r[1],True) for r in b)),gold)
    totals={};values={}
    for m,rs in geom.items():
        detected=np.array(['detected' in rs[k] for k in keys],int)
        close=np.array([rs[k].get('detected',{}).get('close',False) for k in keys],int)
        values[m]=dict(close=close,detected=detected)
        totals[m]={}
        for tag,sl in [('all',slice(None)),('person',slice(48,None)),('other',slice(0,48))]:
            totals[m][tag]=dict(missing=int((1-detected)[sl].sum()),far=int((detected-close)[sl].sum()),close=int(close[sl].sum()))
    deltas={}
    for a,b in [('frame','solo'),('joint','alloy'),('depth','joint'),('joint','reference')]:
        row=deltas[a+'_minus_'+b]={}
        for metric,x in values[a].items():
            diff=x-values[b][metric]
            row[metric]=dict(gained=int((diff>0).sum()),lost=int((diff<0).sum()),
              interval=interval(diff,np.array([int(k[:2]) for k in keys]),True,24))
    ps=read('holdout')
    ranks={(r['method'],r['key']):r['rank'] for r in read('fresh_scores')}
    plans=read('fresh_joint')
    groups={}
    for k,v in plans.items():
        r=ps[int(k[:2])]
        name='empty' if not v['layers'] else 'figure_only' if all('figure' in l for l in v['layers']) else 'props'
        stats=groups.setdefault(name,dict(n=0,parti=0,joint=0,reference=0,indices=[]))
        stats['n']+=1
        stats['parti']+=int(r['group']=='parti')
        stats['indices'].append(k)
        for m in ('joint','reference'):stats[m]+=int(ranks[m,k]==1)
    save('diagnosis',dict(geometry=totals,differences=deltas,broad=groups))
if __name__=='__main__':study()
