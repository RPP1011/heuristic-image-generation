"""Independent scoring of finished images, including swap consistency."""
from report import read,interval
import json
from pathlib import Path
import numpy as np

# Caption-only review before rendering. "On" must express physical support
# between the two extracted nouns, including a vehicle, surface or part thereof.
SUPPORT=[0,2,3,4,5,6,7,12,13,14,15,16,18,19,21,24,25,26,29,33,35,38,39,41,42,43,44,45]

def grade(row,p,t):
    (u,a),(v,b)=row[p['first']],row[p['second']]
    if min(u,v)<t:return [0,0,0]
    dx=(b[0]+b[2]-a[0]-a[2])/2
    dy=(b[1]+b[3]-a[1]-a[3])/2
    if p['relation']=='left':return [1,int(dx>0),int(dx>0)]
    if p['relation']=='above':return [1,int(dy>0),int(dy>0)]
    # A permissive image-space support proxy. Boxes must overlap in x and
    # A's bottom must lie near or inside the upper portion of B.
    h=min(a[3]-a[1],b[3]-b[1])
    overlap=min(a[2],b[2])-max(a[0],b[0])
    ok=dy>0 and overlap>=.2*min(a[2]-a[0],b[2]-b[0]) and -.15*h<=a[3]-b[1]<=.65*h
    return [1,int(dy>0),int(ok)]

def analyze(group,t):
    paired=group=='paired'
    ps=read('pairs' if paired else group)
    boxes=read(group+'_boxes')
    scores=read(group+'_scores')
    hashes=read(group+'_hashes')
    times=read(group+'_time')
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in range(2)]
    if not paired:keys=[k for k in keys if int(k[:2]) in SUPPORT]
    activated=np.array([hashes['perch'][k][1]>0 for k in keys])
    rels=np.array([ps[int(k[:2])]['relation'] for k in keys])
    clusters=np.array([ps[int(k[:2])].get('pair',int(k[:2])) for k in keys])
    result={'activated':int(activated.sum()),'total':len(keys)}
    flags={}
    for m in hashes:
        assert len(hashes[m])==2*len(ps)
        arr=flags[m]=np.array([grade(boxes[m+'/'+k],ps[int(k[:2])],t) for i,k in enumerate(keys)])
        sc=sorted([r for r in scores if r['method']==m and r['key'] in keys],key=lambda r:r['key'])
        assert [r['key'] for r in sc]==keys
        tm=np.array([times[m][k] for k in keys])
        z=result[m]=dict(both=int(arr[:,0].sum()),direction=int(arr[:,1].sum()),strict=int(arr[:,2].sum()),
          active_strict=int(arr[activated,2].sum()),rank1=sum(r['rank']==1 for r in sc),
          align=round(float(np.mean([s['align'] for s in sc])),5),aesthetic=round(float(np.mean([s['aesthetic'] for s in sc])),4),
          ms=np.percentile(tm[:,0],[50,95]).round(2).tolist(),rss=int(tm[:,1].max()),cuda=int(tm[:,2].max()))
        for r in sorted(set(rels)):
            x=arr[rels==r]
            z[r]=[len(x),*x.sum(0).tolist()]
        if paired:
            # Adjacent rows reverse roles, keeping seed fixed. Require BOTH directions.
            x=arr.reshape(-1,2,2,3)
            z['reversed']=x.min(1).sum((0,1)).tolist()
            z['clip_correct']=sum(s['reverse_margin']>0 for s in sc)
    for m in hashes:
        if m=='perch':continue
        result['perch_minus_'+m]={k:interval(d,clusters) for k,d in zip(
            ['both','direction','strict'],(flags['perch']-flags[m]).T)}
    return result

if __name__=='__main__':
    out={}
    for name in ['paired','natural']:
        out[name]={str(t):analyze(name,t) for t in [.3,.5,.7]}
        print(name,out[name]['0.5'])
    Path('relations.json').write_text(json.dumps(out,indent=2)+'\n')
