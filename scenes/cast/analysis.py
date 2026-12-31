"""Analyze preselected COCO targets, reuse and prompt sensitivity with no neural dependencies."""
from collections import Counter
import re,json
from report import interval,read
from pathlib import Path
import numpy as np

def reuse(rows):
    def sources(v):return {s[3] for s in v}
    ids=[r[3] for v in rows.values() for r in v]
    hits=[bool(sources(v)&sources(rows[k[:-1]+'1'])) for k,v in rows.items() if k.endswith('0')
          and v and rows[k[:-1]+'1']]
    n=sum(len(v) for v in rows.values())
    assert n==len(ids)
    return dict(instances=n,unique=len(set(ids)),effective=round(n*n/sum(v*v for v in Counter(ids).values()),2),
        shared=[sum(hits),len(hits)],changed=sum(s[1]!=s[2] for v in rows.values() for s in v))

def main():
    db=read('model')
    scores=read('focus_scores')
    boxes=read('focus_boxes')
    rows=read('focus')
    seen=read('exclude')
    other=read('holdout')
    assert len(rows)==len({p['image'] for p in rows})==96
    assert not {p['image'] for p in rows}&(set(seen['image'])|{p.get('image') for p in other})
    assert not {p['text'].lower() for p in rows}&(set(seen['text'])|{p['text'].lower() for p in other})
    names=sorted(db['groups'])
    traces=read('focus_trace')
    hashes=read('focus_hashes')
    keys=sorted(hashes['perch'])
    assert len(keys)==192
    groups=np.repeat([names.index(p['target']) for p in rows],2)
    cue=np.repeat([any(re.search(r'\b('+words.replace(' ','|')+r')\b',p['text'].lower()) for words in db['cues'].values()) for p in rows],2)
    found=np.array([any(v[0]==rows[i//2]['target'] for v in traces['perch'][k]) for i,k in enumerate(keys)])
    both=cue&found
    out=dict(n=len(keys),n_classes=len(set(groups)),found=int(found.sum()),cue=int(cue.sum()),cue_target=int(both.sum()))
    print(out)
    data={}
    for m in hashes:
        sc=sorted([r for r in scores if r['method']==m],key=lambda r:r['key'])
        assert keys==[r['key'] for r in sc]
        det=np.array([boxes[m+'/'+k][rows[i//2]['target']][0] for i,k in enumerate(keys)])
        a=data[m]=np.array([[det[i]>=.5,s['rank']==1,s['align'],s['aesthetic'],sc[i-i%2]['seed_distance'],det[i]] for i,s in enumerate(sc)],float)
        z=out[m]=dict(detected=[int((det>=t).sum()) for t in [.3,.5,.7]],
            present_hits=int(a[found,0].sum()),cue_hits=int(a[both,0].sum()),
            caption=int(a[:,1].sum()),align=float(a[:,2].mean()),aesthetic=float(a[:,3].mean()),diversity=float(a[:,4].mean()))
        if m in traces:z['reuse']=reuse(traces[m])
        print(m,z)
    out['broad_reuse']={m:reuse(v) for m,v in read('fresh_trace').items()}
    print(out['broad_reuse'])
    for b in ['perch','quality','best','reference']:
        diff=data['cast']-data[b]
        d=out['cast_minus_'+b]={k:interval(x,groups) for k,x in zip(
            ['hit','caption','cosine','aesthetic','diversity','confidence'],diff.T)}
        if both.any():d['cue_hit']=interval(diff[both,0],groups[both])
        d['wins_losses']=[int((diff[:,0]==t).sum()) for t in [1,-1]]
        d['changed_images']=sum(hashes[b][k][0]!=hashes['cast'][k][0] for k in keys)
        print(b,d)
    Path('analysis.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
