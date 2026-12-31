"""Which neighboring instances occupy the region inside an object's outer boundary?"""
from align import get,save,raster
import numpy as np,cv2 as cv,base64
from collections import defaultdict,Counter
from parts import Bank
from relief import paths
from consensus_fit import examples

def fit():
    lib=Bank()
    index=examples(lib)
    ids={i for c,i,a in index.values()}
    ann=get('anno.zip','annotations/instances_train2017.json','113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268')
    cats={r['id']:r['name'] for r in ann['categories']}
    by=defaultdict(dict)
    for r in ann['annotations']:
        if r['image_id'] in ids and not r['iscrowd']:by[r['image_id']][r['id']]=r
    out={};stats=defaultdict(list)
    for k,(c,i,_) in sorted(index.items()):
        target=by[i][k]
        b=target['bbox']
        mask=paths(lib.get(k)['outline'])
        ref=raster(target['segmentation'],b,192)
        fit=cv.countNonZero(mask&ref)/max(1,cv.countNonZero(mask|ref))
        hull=np.zeros_like(mask)
        cv.fillConvexPoly(hull,cv.convexHull(cv.findNonZero(mask)),1)
        others=np.zeros_like(mask)
        what=[]
        x,y,w,h=b
        for j,q in by[i].items():
            if j==k:continue
            a,d,u,v=q['bbox']
            if not (x<a+u and a<x+w and y<d+v and d<y+h):continue
            if q['area']>w*h*.85:continue
            m=raster(q['segmentation'],b,192)&hull
            if m.sum()<.012*hull.sum():continue
            others|=m
            what.append([cats[q['category_id']],round(float(m.sum()/hull.sum()),4)])
        coverage=float(others.sum()/hull.sum())
        inside=float((others&mask).sum()/mask.sum())
        stats[c].append((coverage,inside,fit))
        if coverage>=.025 and fit>=.68:
            out[str(k)]=dict(coverage=round(coverage,4),inside=round(inside,4),labels=what,
                mask=base64.b64encode(cv.imencode('.png',others*255,[cv.IMWRITE_PNG_COMPRESSION,9])[1]).decode())
    save('ownership',out)
    info={c:np.mean(a,axis=0).round(4).tolist() for c,a in stats.items()}
    save('occupancy',info)
    print(len(out),len(index),sorted(info.items(),key=lambda x:-x[1][0])[:16],flush=True)
if __name__=='__main__':fit()
