"""Fit count-conditioned group geometry on COCO train2017. No evaluation annotations."""
from collections import defaultdict,Counter
from pathlib import Path
from zipfile import ZipFile
import json,numpy as np

def groups(split):
    with ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_'+split+'2017.json'))
    names={r['id']:r['name'] for r in data['categories']}
    groups=defaultdict(list)
    for r in data['annotations']:
        if r['iscrowd'] or r['area']<144:continue
        groups[(r['image_id'],names[r['category_id']])].append(r['bbox'])
    return groups

def descriptor(boxes):
    # Sort by horizontal position and represent a group up to translation and uniform scale.
    b=np.array(boxes,float)
    centers=b[:,:2]+b[:,2:]*.5
    span=b[:,2:].max(1)
    order=np.lexsort((centers[:,1],centers[:,0]))
    extent=np.ptp(centers,axis=0).max()
    s=max(span)
    if s<32 or extent<.28*s or min(span)<.12*s:return
    points=np.column_stack(((centers-centers.mean(0))/s,span/s))[order]
    return points

def fit(samples,n):
    x=np.asarray(samples).reshape(len(samples),3*n)
    # Lloyd's algorithm, deterministic farthest-first initialization after a central seed.
    x=np.clip(x,-5,5)
    centers=[x[np.argmin(np.sum((x-np.median(x,axis=0))**2,1))]]
    distances=np.full(len(x),np.inf)
    for j in range(min(10,int(np.sqrt(len(x)/3)))-1):
        distances=np.minimum(distances,np.sum((x-centers[-1])**2,1))
        centers.append(x[distances.argmax()])
    centers=np.array(centers)
    for j in range(20):
        labels=(np.sum(centers**2,1)-2*x@centers.T).argmin(1)
        updated=np.array([x[labels==i].mean(0) if (labels==i).any() else c for i,c in enumerate(centers)])
        if np.allclose(updated,centers):break
        centers=updated
    return [dict(weight=int((labels==i).sum()),points=c.reshape(n,3).round(4).tolist())
            for i,c in enumerate(centers) if (labels==i).sum()]

def train():
    bins=defaultdict(list)
    counts=defaultdict(Counter)
    for (_,name),boxes in groups('train').items():
        n=len(boxes)
        if n<2:continue
        counts[name][min(n,6)]+=1
        if n>6:continue
        x=descriptor(boxes)
        if x is None:continue
        for k in ('*',name):bins[k,n].append(x)
    models={f'{k}|{n}':fit(xs,n) for (k,n),xs in sorted(bins.items()) if len(xs)>=16}
    out=dict(models=models,counts=counts)
    Path('groups.json').write_text(json.dumps(out,separators=(',',':'),sort_keys=True)+'\n')
    print(len(models),sum(len(x) for x in models.values()),sum(len(bins['*',i]) for i in range(2,7)))
    print('DONE')
if __name__=='__main__':train()
