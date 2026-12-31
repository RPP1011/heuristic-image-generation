"""Matched, exploratory contrast on previously evaluated prompts. No tuning or model selection."""
from report import read,interval
from plan import save
import numpy as np
from pair import box,feature,score
def compare(g):
    base=read(g+'_guard')
    cap=read(g+'_cap')
    keys=sorted(cap)
    changed=[k for k in keys if cap[k]['sha']!=base[k]['sha']]
    s=read(g+'_scores')+read(g+'_cap_scores')
    boxes={**read(g+'_boxes'),**read(g+'_cap_boxes')}
    eligible=[k for k in keys if 'cap/'+k in boxes]
    out=dict(changed=len(changed),eligible=len(eligible))
    vals={}
    ps=read('natural') if g=='natural' else None
    for m in ('vista','guard','cap'):
        d={t['key']:t for t in s if t['method']==m}
        v=vals[m]=dict(hit=np.array([int(d[k]['rank']==1) for k in keys]),alignment=np.array([d[k]['align'] for k in keys]),
            aesthetic=np.array([d[k]['aesthetic'] for k in keys]),detected=np.array([int(all(t[0]>=.5 for t in boxes[m+'/'+k].values())) for k in eligible]))
        if ps:
            close=[]
            for k in keys:
                p=ps[int(k[:2])]
                a,b=[boxes[m+'/'+k][name] for name in p['pair']]
                gold=feature(*map(box,p['boxes']))
                close.append(int(min(a[0],b[0])>=.5 and score(feature(box(a[1],True),box(b[1],True)),gold)['close']))
            v['close']=np.array(close)
        out[m]={name:int(a.sum()) if name in ('detected','hit','close') else round(float(a.mean()),6) for name,a in v.items()}
    for base in ('vista','guard'):
        e=out['cap_minus_'+base]={}
        for name,x in vals['cap'].items():
            ix=eligible if name=='detected' else keys
            e[name]=interval(x-vals[base][name],np.array([int(k[:2]) for k in ix]),g=='natural' or (g=='fresh' and name!='detected'),cut=24 if g=='natural' else 48)
    print(g,out['cap'])
    return out
if __name__=='__main__':save('cap_results',{g:compare(g) for g in ('fresh','natural','focus')})
