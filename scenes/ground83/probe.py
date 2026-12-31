"""Matched-pair audits. Keep both seeds and both prompts together in the bootstrap."""
from collections import Counter
from plan import read,save
from report import interval
from manifest import METHODS
from ground import canonical
import numpy as np

def evaluate():
    ps=read('focus')
    boxes=read('focus_boxes')
    inst=read('focus_instances')
    margins={(r['method'],r['key']):r['action_margin'] for r in read('focus_scores')}
    rows=[]
    for m in METHODS:
        plans=read('focus_'+m) if m!='reference' else {}
        for i in range(0,len(ps),2):
            q=ps[i];a=q['pair'][0]
            assert q['pair']==ps[i+1]['pair'] and q['seeds']==ps[i+1]['seeds']
            count=q['task']=='count'
            for seed in [0,1]:
                keys=[f'{idx:02d}-{seed}' for idx in [i,i+1]]
                hits=[];logical=[];extras=[];on=None
                for j,k in enumerate(keys):
                    key=m+'/'+k
                    obs=Counter(d[0] for d in inst[key])
                    if plans:pred=Counter(canonical(v['kind']) for v in plans[k]['layers'])
                    if count:
                        hits.append(int(obs[a]==j+1))
                        if plans:logical.append(int(pred[a]==j+1))
                    else:
                        b=q['pair'][1]
                        hits.append(int(obs[a]>=1 and (obs[b]>0)==bool(j)))
                        if plans:logical.append(int(pred[a]>=1 and (pred[b]>0)==bool(j)))
                        if j and hits[-1]:
                            x,y,u,v=boxes[key][a][1]
                            z,t,w,h=boxes[key][b][1]
                            on=int(x<=(z+w)/2<=u and y<=(t+h)/2<=v)
                    extras.append(sum(n for c,n in obs.items() if c not in q['pair'][:1+j]))
                margin=sum(margins[m,k] for k in keys)
                rows.append(dict(method=m,group=i//2,seed=seed,task=q['task'],first=hits[0],second=hits[1],
                    both=int(all(hits)),strict=int(all(hits) and (count or on==1)),no_extra=int(extras[0]==0),
                    exact=int(all(hits) and sum(extras)==0),extra=extras,plan=int(all(logical)) if plans else None,
                    assignment=1 if margin>1e-6 else 0 if margin < -1e-6 else .5))
    save('probe_rows',rows)
    out={}
    for name,lo,hi in [('aliases',0,8),('simple',8,16),('count',0,16),('support',16,32)]:
        tab=out[name]={}
        vals={}
        for m in METHODS:
            v=[q for q in rows if q['method']==m and lo<=q['group']<hi]
            ids=[q['group'] for q in v]
            vals[m]={k:np.array([q[k] for q in v]) for k in ('first','second','both','strict','no_extra','exact','assignment')}
            tab[m]=dict(n=len(v),**{k:float(a.sum()) for k,a in vals[m].items()})
            if m!='reference':tab[m]['plan']=sum(q['plan'] for q in v)
        for a,b in [('ground','consensus'),('ground','place'),('resolve','consensus'),('place','resolve'),('clean','consensus'),('ground','reference')]:
            tab[a+'_minus_'+b]={k:interval(vals[a][k]-vals[b][k],ids) for k in vals[a]}
        print(name,[(m,tab[m]['both'],tab[m]['strict']) for m in METHODS])
    save('probe',out)

def effects():
    out={}
    for g in ('fresh','natural','focus'):
        h=read(g+'_hashes')
        table=out[g]={}
        for m in METHODS[:-1]:
            p=read(g+'_'+m)
            table[m]=dict(n=len(p),removed=sum(len(v['binding'].get('blocked',[])) for v in p.values()),
                 other=sum(len(v['binding'].get('other',[])) for v in p.values()),
                 repair=sum(bool(v['binding']['mended']) for v in p.values()),
                 changes=sum(h[m][k]!=h['consensus'][k] for k in p),
                 operations=Counter(v['binding']['action'] for v in p.values()))
    links=read('links')
    out['links']=dict(n=len(links),test=[sum(r['held'][i] for r in links.values()) for i in (0,1)])
    save('effects',out)
if __name__=='__main__':evaluate();effects()
