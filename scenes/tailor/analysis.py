"""Paired focused evaluation and representation diagnostics from frozen measurements."""
import json
from pathlib import Path
import numpy as np
from report import interval,read
from collections import Counter

def describe(traces):
    rows=[r for group in traces.values() for r in group]
    ids=Counter(r['id'] for r in rows)
    shared=[]
    for k,v in traces.items():
        if not k.endswith('0') or not v:continue
        w=traces[k[:-1]+'1']
        if w:shared.append(bool({r['id'] for r in v}&{r['id'] for r in w}))
    return dict(actors=len(rows),distinct=len(ids),shared=[sum(shared),len(shared)],
        most_common=ids.most_common(5),folded=[sum(r["folded"] for r in rows),sum(r["total"] for r in rows)],
        crop_frames=sum(r['cropped']>0 for r in rows),
        mean_before=float(np.mean([r['before'] for r in rows])),mean_after=float(np.mean([r['after'] for r in rows])),
        improved=sum(r['before']>r['after'] for r in rows))

def pose_error(points,key,goal):
    score,detected=points[key]
    if score<.5:return np.zeros(4)
    # Allow a global left/right permutation for ambiguity in back and side views.
    k=np.array(detected)
    q=np.array(goal['goal'])
    flip=[0,2,1,4,3,6,5,8,7,10,9,12,11]
    d=np.linalg.norm(np.stack([k,k[flip]])-q,axis=2)/goal['unit']
    z=d[np.minimum(d,2).sum(1).argmin()]
    return np.array([1,np.mean(z<=.4),np.mean(z[[5,6,11,12]]<=.4),np.mean(z<=.2)])

def focus():
    rows=read("focus")
    old=read('exclude')
    seen=read('holdout')
    for field in ['image','text']:
        normalize=lambda x:x.lower() if field=='text' else x
        values={normalize(r[field]) for r in rows}
        assert len(values)==len(rows)==96 and not values.intersection(old[field])
        assert not values.intersection(normalize(r[field]) for r in seen if field in r)
    assert all((r['index']==i) and (bool(r['props'])==(i<64)) for i,r in enumerate(rows))
    hashes=read('focus_hashes')
    trace=read('focus_trace')['tailor']
    keys=sorted(trace)
    scores=read('focus_scores')
    boxes=read('focus_boxes')
    points=read('keypoints')
    out={'focus':describe(trace),'broad':describe(read('fresh_trace')['tailor'])}
    n=np.array([len(trace[k]) for k in keys])
    assert len(keys)==192
    out['actor_histogram']=dict(Counter(str(int(v)) for v in n))
    assert (n[::2]==n[1::2]).all()
    groups=np.arange(192)//2
    # For focus, stratify by 64 prop / 32 other prompts.
    def ci(x,g=groups):return interval(x,g,True,cut=64)
    store={}
    pose={}
    for m in ['perch','whole','tailor','reference']:
        s={r['key']:r for r in scores if r['method']==m}
        assert sorted(s)==keys==sorted(hashes[m])
        X=[]
        for i,k in enumerate(keys):
            labels=rows[i//2]['props']
            q=boxes[m+'/'+k]
            assert set(q)==set(['person']+labels)
            found=q['person'][0]>=.5
            props=all(q[c][0]>=.5 for c in labels)
            X.append([found,props,found and props,s[k]['rank']==1,s[k]['align'],s[k]['aesthetic'],s[k[:-1]+'0']['seed_distance']])
        a=store[m]=np.array(X,float)
        z=out[m]=dict(person=int(a[:,0].sum()),prop=int(a[:128,1].sum()),both=int(a[:128,2].sum()),
            caption=int(a[:,3].sum()),align=float(a[:,4].mean()),aesthetic=float(a[:,5].mean()),diversity=float(a[:,6].mean()),
            person_single=int(a[n==1,0].sum()),person_absent=int(a[n==0,0].sum()),
            unique=len({v[0] for v in hashes[m].values()}))
        if m=='reference':continue
        pose[m]=np.array([pose_error(points,m+'/'+k,trace[k][0]) for k in keys if len(trace[k])==1])
        z['keypoint_metrics']=pose[m].mean(0).tolist()
    common=(pose['whole'][:,0]==1)&(pose['tailor'][:,0]==1)
    out['common']=dict(n=int(common.sum()))
    for m in ('whole','tailor'):
        if common.any():out['common'][m]=pose[m][common].mean(0).tolist()
    for m in ('whole','perch','reference'):
        v=store['tailor']-store[m]
        delta=out['tailor_minus_'+m]=dict(person=ci(v[:,0]),props=ci(v[:128,1],groups[:128]),both=ci(v[:128,2],groups[:128]),
            caption=ci(v[:,3]),align=ci(v[:,4]),aesthetic=ci(v[:,5]),diversity=ci(v[:,6]),
            gains_losses=[int(sum(v[:,0]==t)) for t in [1,-1]],
            changed=sum(hashes['tailor'][k][0]!=hashes[m][k][0] for k in keys))
        if m in pose:
            x=pose['tailor']-pose[m]
            delta['pose']=[ci(v,groups[n==1]) for v in x.T]
            if m=='whole' and common.any():delta['pose_common']=ci(x[common,1],groups[n==1][common])
    # Separate out the effect on broad named categories.
    presence=read('fresh_presence')
    for m in ['perch','tailor','reference']:
        qs=[row for key,row in presence.items() if key.startswith(m+'/')]
        def hits(person):
            a=[s>=.5 for q in qs for k,s in q.items() if (k=='person')==person]
            return [sum(a),len(a)]
        out[m]['broad_classes']={'people':hits(True),'other':hits(False)}
    print(out)
    Path('analysis.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':focus()
