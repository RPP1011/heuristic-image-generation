"""Evaluate both members of each matched prompt pair from rendered pixels."""
from plan import read,save
from manifest import METHODS
from report import interval
from calibrate import drop
import numpy as np

def evaluate():
    prompts=read('focus')
    boxes=read('focus_boxes')
    keypoints=read('keypoint_rows')
    scores={(r['method'],r['key']):r for r in read('focus_scores')}
    hashes=read('focus_hashes')
    rows=[]
    for m in METHODS:
        plans=read('focus_'+m) if m!='reference' else None
        for i in range(0,len(prompts),2):
            p,q=prompts[i:i+2]
            assert p['group']==q['group'] and p['seeds']==q['seeds'] and p['pair']==q['pair']
            task=p['task']
            for seed in (0,1):
                keys=[f'{j:02d}-{seed}' for j in [i,i+1]]
                a,b=keys
                sig=[scores[m,k]['action_margin'] for k in keys]
                clip=float(sum(sig))
                visible=[];values=[];correct=[];planned=[]
                for j,k in enumerate(keys):
                    det=boxes[m+'/'+k]
                    found=min(r[0] for r in det.values())>=.5
                    visible.append(found)
                    val=plan=None
                    if task=='posture':
                        conf,xy=keypoints['focus/'+m+'/'+k]
                        if conf>=.5:val=drop(xy)
                        if plans:
                            figs=[l['figure'] for l in plans[k]['layers'] if 'figure' in l]
                            if len(figs)==1:plan=drop(figs[0]['xy'])
                        ok=val is not None and (val>=.55)==bool(j)
                    else:
                        axis=int(task=='vertical')
                        def location(v):return (v[axis]+v[axis+2])/2048
                        if found:
                            t,u=[location(det[c][1]) for c in p['pair']]
                            val=t-u
                        if plans:
                            matches=[[l['xy'[axis]] for l in plans[k]['layers'] if l['kind']==c] for c in p['pair']]
                            if all(len(x)==1 for x in matches):plan=matches[0][0]-matches[1][0]
                        ok=val is not None and (2*j-1)*val>.04
                    values.append(val);planned.append(plan);correct.append(int(ok))
                def directed(x):
                    return int(None not in x and x[1]-x[0]>(.20 if task=='posture' else .08))
                rows.append(dict(method=m,task=task,group=i//2,seed=seed,keys=keys,
                    values=values,planned=planned,changed=int(hashes[m][a]!=hashes[m][b]),
                    measured=int(None not in values),directed=directed(values),planned_direction=directed(planned) if plans else None,
                    correct=sum(correct),both=int(all(correct)),grounded=int(all(correct) and all(visible)),
                    detected=int(all(visible)),clip_margin=clip,assignment=1. if clip>1e-6 else 0. if clip< -1e-6 else .5,
                    clip_wins=sum(int(v>0) for v in sig)))
    save('counter_rows',rows)

def report():
    rows=read('counter_rows')
    out={}
    for t in ('posture','horizontal','vertical','spatial','all'):
        def include(v):return t=='all' or v['task']==t or (t=='spatial' and v['task']!='posture')
        box=out[t]={}
        by={}
        for m in METHODS:
            r=[v for v in rows if v['method']==m and include(v)]
            ids=[x['group'] for x in r]
            by[m]={k:np.array([v[k] for v in r]) for k in ['directed','both','grounded','assignment','detected']}
            v=box[m]=dict(n=len(r))
            for k in ('changed','measured','directed','correct','both','grounded','detected','clip_wins'):
                v[k]=sum(a[k] for a in r)
            if m!='reference':v['plan']=sum(a['planned_direction'] for a in r)
            v['assignment']=round(float(np.mean(by[m]['assignment'])),6)
        for a,b in [('enact','atelier'),('pose','atelier'),('pose','scramble'),('layout','atelier'),('enact','reference')]:
            box[a+'_minus_'+b]={k:interval(by[a][k]-by[b][k],ids) for k in by[a]}
        print(t,[(m,box[m]['both'],box[m]['grounded'],box[m]['assignment']) for m in METHODS])
    save('counter',out)
if __name__=='__main__':evaluate();report()
