"""Held-out annotation audit after pair ranking and fitting. Never imported by the generator."""
from round6.parents import pairs
from round6.shared import *
from pycocotools import mask as masks
from zipfile import ZipFile
from collections import defaultdict
def targets():
    archive=R/'work/paco.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80'
    with ZipFile(archive) as f:ann=json.loads(f.read('paco_lvis_v1_test.json'))
    objects={a['id']:a for a in ann['annotations'] if a['category_id'] in [207,94]}
    out=defaultdict(list)
    for split,cat,obj in [('cars',2444,207),('bikes',2447,94)]:
        ids=set(manifest[split])
        for a in ann['annotations']:
            i=a['image_id']
            if i not in ids or a['category_id']!=cat:continue
            parent=objects[a['obj_ann_id']]
            assert parent['category_id']==obj and parent['image_id']==i
            m=masks.decode(a['segmentation'])
            n,labels,stats,_=cv2.connectedComponentsWithStats(m)
            out[split,i].append((a['obj_ann_id'],parent['bbox'],labels,stats[:,4]))
        print(split,len(ids),sum(bool(out[split,i]) for i in ids))
    return out
def overlaps(q,labels,areas):
    x,y,s=q
    x-=s//2;y-=s//2
    inside=labels[max(y,0):max(y+s,0),max(x,0):max(x+s,0)]
    inter=np.bincount(inside.ravel(),minlength=len(areas))
    return (inter/(areas+int(s)**2-inter))[1:]
def score(p,split,T):
    j,*xy=[int(i) for i in p]
    i=manifest[split][j];x,y=(np.array(xy[:2])+xy[3:5])/2
    best=0.;single=0.;mid=False;parent=None
    for obj,(u,v,w,h),labels,area in T[split,i]:
        mid |= bool(u<=x<u+w and v<=y<v+h)
        a,b=overlaps(xy[:3],labels,area),overlaps(xy[3:],labels,area)
        single=max(single,float(a.max(initial=0)),float(b.max(initial=0)))
        # The best injective assignment must use one of the top two components per side.
        for k in np.argsort(-a)[:2]:
            for l in np.argsort(-b)[:2]:
                if k!=l and min(a[k],b[l])>best:best=float(min(a[k],b[l]));parent=obj
    return dict(photo=i,coords=xy,best_min_iou=best,vehicle=parent,hit=best>=.2,one=single>=.2,mid=mid)
def branches(split):
    for method,modes in pairs(split).items():
        for k,p in enumerate(modes):yield method+str(k),p
    # Additional dense appearance ablation, ordered by the same appearance score as the geometry model.
    a=np.load(R/'reciprocal'/f'{split}_pool.npy')
    rank=np.argsort(-a[:,7],kind='stable')
    yield 'dense_appearance',a[rank[np.sort(np.unique(a[rank,0],return_index=True)[1])],:7]
def main():
    T=targets();summary={};allrows={}
    for split in ['cars','bikes']:
        summary[split]={};allrows[split]={}
        for key,p in branches(split):
            assert len(np.unique(p[:,0]))==len(p)
            rows=[score(q,split,T) for q in p[:25]]
            d=dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in ['hit','one','mid']})
            print(split,key,d)
            summary[split][key]=d;allrows[split][key]=rows
    (R/'metrics.json').write_text(json.dumps(summary,indent=2))
    (R/'audit.json').write_text(json.dumps(allrows,indent=1))
if __name__=='__main__':main()
