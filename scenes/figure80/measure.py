"""Measure actor-specific differences and test for accidental keypoint agreement."""
from plan import read,save
from report import interval
from manifest import METHODS
from keypoints import cases
from collections import Counter
import numpy as np

def normalized(x):
    return (x-(x.max(0)+x.min(0))/2)/np.ptp(x,axis=0).max()

def pose_control():
    rows=read('keypoint_rows')
    # Fit every alternative plan to the true plan's center and longest span.
    # Ignore both seeds of the same caption in the mismatch condition.
    samples=list(cases())
    out={}
    for m in METHODS[:-1]:
        ids=[];a=[]
        for g,k,xy in samples:
            score,pred=rows['/'.join((g,m,k))]
            true=wrong=0.
            if score>=.5:
                p=(np.array(pred)-(xy.max(0)+xy.min(0))/2)/np.ptp(xy,axis=0).max()
                alt=np.stack([normalized(z) for group,key,z in samples if (group,key[:2])!=(g,k[:2])])
                def hits(q):
                    def ratio(z):return (np.linalg.norm(z-q,axis=-1)<=.10).mean(-1)
                    return np.maximum(ratio(p),ratio(p[[0,2,1,4,3,6,5,8,7,10,9,12,11]]))
                true=hits(normalized(xy));wrong=hits(alt).mean()
            ids.append(int(k[:2])+(96 if g=='natural' else 0))
            a.append([true,wrong])
        a=np.array(a)
        out[m]=dict(target=round(float(a[:,0].mean()),6),mismatched=round(float(a[:,1].mean()),6),
            advantage=interval(a[:,0]-a[:,1],ids))
    return out

def report():
    out={'pose_control':pose_control()}
    used=[];combinations=[];outside=[]
    forbidden=set(r['image'] for g in ('holdout','natural') for r in read(g) if 'image' in r)
    for g in ('natural','fresh'):
        logs=read(g+'_atelier')
        h=read(g+'_hashes')
        active=[];absent=[];actors=0
        for k,p in sorted(logs.items()):
            figs=[l['figure'] for l in p['layers'] if 'figure' in l]
            (active if figs else absent).append(k)
            blocked={i for l in p['layers'] for i in l['images']+l.get('figure',{}).get('images',[])}
            for f in figs:
                actors+=1
                bank=[v['image'] for v in f['patterns']]
                assert len(set(bank))==5 and not (set(bank)&(blocked|forbidden))
                used.extend(bank);combinations.append(tuple(sorted(bank)))
                outside.append(int(((np.array(f['xy'])<0)|(np.array(f['xy'])>=1024)).any()))
        assert all(h[m][k]==h['context'][k] for k in absent for m in METHODS[:-1])
        scores={(s['method'],s['key']):s for s in read(g+'_scores')}
        table=out[g]=dict(active=len(active),unchanged=len(absent),actors=actors)
        ids=[int(k[:2]) for k in active]
        for m in METHODS:
            def vals(m):
                return np.array([[s['rank']==1,s['align'],s['aesthetic']] for s in (scores[m,k] for k in active)])
            v=vals(m);base=vals('context')
            table[m]=dict(hits=int(v[:,0].sum()),align=round(float(v[:,1].mean()),6),aesthetic=round(float(v[:,2].mean()),6),
               delta={name:interval(v[:,i]-base[:,i],ids) for i,name in enumerate(['hit','align','aesthetic'])})
    out['patterns']=dict(uses=len(used),images=len(set(used)),most_common=Counter(used).most_common(3),
        groups=len(combinations),unique_groups=len(set(combinations)),off_canvas=sum(outside))
    print(out['patterns'],out['pose_control']['atelier']);save('measure',out)
if __name__=='__main__':report()
