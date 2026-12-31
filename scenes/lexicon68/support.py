"""Image evidence for proposed links. COCO class presence is not a synonym judgment."""
from lexicon import dictionary
from selective import accept
from plan import read,save
from collections import defaultdict,Counter
import json,zipfile
import numpy as np

def support():
    excluded={r['image'] for g in ('holdout','natural','focus') for r in read(g) if 'image' in r}
    with zipfile.ZipFile('anno.zip') as z:
        a=json.load(z.open('annotations/instances_val2017.json'))
        captions=json.load(z.open('annotations/captions_val2017.json'))['annotations']
    cats={c['id']:c['name'] for c in a['categories']}
    labels=defaultdict(set)
    for q in a['annotations']:
        if not q['iscrowd']:labels[q['image_id']].add(cats[q['category_id']])
    rows=defaultdict(list);total=0;images=set()
    d=dictionary()
    for q in captions:
        i=q['image_id']
        if i in excluded:continue
        total+=1;images.add(i)
        for method in ['ancestry','caption','lexicon']:
            picks=d.parse(q['caption'],method)[1]
            for b in picks:
                y=b['kind']
                if not y:continue
                row=[i,q['id'],y,int(y in labels[i]) if y in cats.values() else -1]
                rows[method].append(row)
                if method=='lexicon' and all(map(accept,picks)):rows['selective'].append(row)
    save('proposals',dict(n=total,images=len(images),rows=rows))

def summary():
    data=read('proposals')
    report=dict(n=data['n'],images=data['images'],methods={})
    for method,rows in data['rows'].items():
        known=[r for r in rows if r[-1]>=0]
        by=defaultdict(Counter)
        for i,_,_,t in known:by[i][t]+=1
        counts=np.array([[a[1],a[1]+a[0]] for a in by.values()])
        rng=np.random.default_rng(6801)
        stats=[]
        for _ in range(100):
            x=counts[rng.integers(len(counts),size=(100,len(counts)))].sum(1)
            stats.extend(x[:,0]/x[:,1])
        n=int(counts[:,0].sum())
        report['methods'][method]=dict(proposed=len(rows),evaluable=len(known),supported=n,
            unsupported=len(known)-n,rate=round(n/len(known),5),interval=np.round(np.percentile(stats,[2.5,97.5]),5).tolist())
    save('support',report);print(report)
if __name__=='__main__':
    import sys
    if '--summary' not in sys.argv:support()
    summary()
