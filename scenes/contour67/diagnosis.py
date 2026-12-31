"""Summarize isolate-vs-scene recoveries. Cluster the bootstrap by prompt."""
from report import read,interval
from pathlib import Path
import numpy as np,json

def diagnose():
    rows=read('isolated')
    scores=read('recognition')
    boxes=read('natural_boxes')
    keys=sorted(rows['vista'])
    ids=np.array([int(k[:2]) for k in keys])
    labels=[k.split('/')[1] for k in keys]
    paired={}
    out=dict(n=len(keys),requested_targets=sum(len(p['seeds'])*sum(c!='person' for c in p['pair']) for p in read('natural')),prompts=len(set(ids)),classes=len(set(labels)),methods={},paired=paired)
    def ci(x):return interval(x,ids,True,24)
    recovered={}
    for m,r in rows.items():
        assert sorted(r)==keys
        iso=np.array([scores[r[k]['sha']].get(name,0.) for k,name in zip(keys,labels)])
        scene=np.array([boxes[m+'/'+k[:4]][name][0] for k,name in zip(keys,labels)])
        a,b=(iso>=.5).astype(int),(scene>=.5).astype(int)
        recovered[m]=dict(isolated=a,scene=b)
        pairs=[(v,r[k[:3]+'1'+k[4:]]) for k,v in r.items() if k[3]=='0' and k[:3]+'1'+k[4:] in r]
        out['methods'][m]=dict(isolated=int(a.sum()),scene=int(b.sum()),both=int(a@b),
            lost=int(a@(1-b)),gained=int(b@(1-a)),neither=int((1-a)@(1-b)),scene_minus_isolated=ci(b-a),
            iou=round(float(np.mean([v['iou'] for v in r.values()])),4),
            donors=len({q['donor'] for q in r.values()}),seed_pairs=len(pairs),
            repeated_donor=sum(u['donor']==v['donor'] for u,v in pairs))
    for m,b in [('intact','vista'),('voted','vista'),('contour','voted'),('accent','contour'),('contour','vista')]:
        paired[m+'_minus_'+b]={k:ci(recovered[m][k]-recovered[b][k]) for k in recovered[m]}
    return out
if __name__=='__main__':
    out=diagnose()
    Path('diagnosis.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(m,v['isolated'],v['scene']) for m,v in out['methods'].items()])
