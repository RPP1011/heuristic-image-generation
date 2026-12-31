"""Group similar annotated silhouettes for a fixed train-only appearance corpus."""
from plan import *
from acquire import fetch
import numpy as np,cv2 as cv
from scipy.cluster.vq import kmeans2
cv.setNumThreads(1)
def polygon(a,n):
    x,y,w,h=a['bbox']
    mask=np.zeros((n,n),np.uint8)
    for contour in a['segmentation']:
        pts=(np.asarray(contour).reshape(-1,2)-[x,y])*[(n-5)/w,(n-5)/h]+2
        cv.fillPoly(mask,[np.rint(pts).astype(np.int32)],1)
    return mask
def gather():
    imgs={r['image']:r for r in read('bank')}
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_train2017.json'))
    cats={r['id']:r['name'] for r in data['categories']}
    candidates=defaultdict(list)
    labels=defaultdict(dict)
    for a in data['annotations']:
        i=a['image_id']
        if a['iscrowd'] or i not in imgs:continue
        name=cats[a['category_id']]
        x,y,w,h=a['bbox']
        W,H=imgs[i]['size']
        if min(w,h)<4 or a['area']<70:continue
        rect=[(x+w/2)/W,(y+h/2)/H,w/W,h/H]
        if name not in labels[i] or labels[i][name][2]*labels[i][name][3]<rect[2]*rect[3]:labels[i][name]=rect
        if min(w,h)<12 or max(w,h)<32 or a['area']<330:continue
        edge=sum([x<2,y<2,x+w>W-2,y+h>H-2])
        # Reduce truncation; retain small objects for categories such as forks.
        score=(a['area']**.5)*(.35**edge)
        candidates[name].append((float(score),a))
    save('labels',labels)
    del data
    groups={}
    for j,name in enumerate(sorted(candidates)):
        rows=[]
        ids=set()
        for score,a in sorted(candidates[name],key=lambda v:-v[0]):
            if a['image_id'] in ids:continue
            ids.add(a['image_id'])
            rows.append((score,a))
            if len(rows)>=480:break
        X=[]
        for score,a in rows:
            m=polygon(a,32)
            x,y,w,h=a['bbox']
            small=cv.resize(m.astype('f'),(14,14),interpolation=cv.INTER_AREA)
            if small[:,:7].sum()<small[:,7:].sum():small=small[:,::-1]
            X.append(np.r_[small.ravel(),3.8*np.log(w/h),1.6*small.mean()])
        X=np.asarray(X)
        count=3 if len(rows)>=150 else 2 if len(rows)>=42 else 1
        centers,classes=kmeans2(X,count,iter=20,minit='++',seed=4321+j)
        output=[]
        for k,mu in enumerate(centers):
            members=np.flatnonzero(classes==k)
            if len(members)<12:continue
            ranked=sorted(members,key=lambda x:np.linalg.norm(X[x]-mu)-1.2*np.log(rows[x][0]+1))
            output.append(dict(n=len(members),rows=[rows[t][1] for t in ranked[:48]]))
        groups[name]=output
        if not output:raise ValueError((name,len(rows)))
    print('groups',len(groups),sum(map(len,groups.values())))
    save('groups',groups)
def discover():
    groups=read('groups')
    bank={r['image']:r for r in read('bank')}
    good={};tried=set()
    parts=[g for grouped in groups.values() for g in grouped]
    while True:
        batch={}
        for g in parts:
            ids=[a['image_id'] for a in g['rows']]
            need=7-sum(i in good for i in ids)
            if need>0:
                for i in [i for i in ids if i not in tried][:need]:batch[i]=bank[i]
        if not batch:break
        good.update(fetch(list(batch.values())))
        tried.update(batch)
        print('pool',len(tried),len(good),flush=True)
    selected={}
    ids=set()
    for name,parts in groups.items():
        selected[name]=[]
        for group in parts:
            rows=[a for a in group['rows'] if a['image_id'] in good][:7]
            if len(rows)<5:continue
            ids.update(r['image_id'] for r in rows)
            selected[name].append([a['id'] for a in rows])
        assert selected[name],name
    save('selected',selected)
    save('sources',[good[i] for i in sorted(ids)])
    print('selected',len(ids),sum(map(len,selected.values())))
if __name__=='__main__':
    import sys
    if '--replay' in sys.argv:
        fetch(read('sources'),True)
    else:
        gather()
        if '--discover' in sys.argv:discover()
    print('DONE')
