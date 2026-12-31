"""Fit small mixtures over relative object boxes in COCO train. No test captions or pixels."""
import json,zipfile,itertools,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

def fit(x):
    a=np.asarray(x,dtype=float)
    # Standardize log size to make one octave comparable to half an object width.
    s=np.array([1.,1.,.65])
    k=1 if len(a)<32 else 2 if len(a)<120 else 3
    means=[np.median(a,0)]
    def cost():return np.sum(((a[:,None]-np.array(means))*s)**2,axis=2)
    for _ in range(1,k):
        ds=cost().min(1)
        means.append(a[np.argsort(ds,kind='stable')[int(.88*len(ds))]])
    for step in range(12):
        idx=cost().argmin(1)
        means=[np.median(a[idx==i],0) if (idx==i).any() else m for i,m in enumerate(means)]
    out=[]
    for j,u in enumerate(means):
        n=int((idx==j).sum())
        if n<4:continue
        spread=1.4826*np.median(abs(a[idx==j]-u),0)
        out.append([n,u.round(5).tolist(),spread.round(5).tolist()])
    return sorted(out,reverse=True)

def main():
    assert hashlib.sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
    with zipfile.ZipFile('anno.zip') as z:
        a=json.load(z.open('annotations/instances_train2017.json'))
    names={v['id']:v['name'] for v in a['categories']}
    areas={v['id']:v['height']*v['width'] for v in a['images']}
    objects=defaultdict(dict)
    for r in a['annotations']:
        i=r['image_id'];c=names[r['category_id']]
        if r['iscrowd'] or r['area']<.0025*areas[i]:continue
        x,y,w,h=r['bbox']
        if min(w,h)<6:continue
        if c not in objects[i] or r['area']>objects[i][c][0]:
            objects[i][c]=(r['area'],x+w/2,y+h/2,max(w,h))
    del a
    groups=defaultdict(list)
    for row in objects.values():
        for u,v in itertools.combinations(sorted(row),2):
            _,x,y,d=row[u];_,X,Y,D=row[v]
            if max(d,D)>10*min(d,D):continue
            dx=abs(X-x)/max(d,D);dy=(Y-y)/max(d,D)
            if max(dx,abs(dy))>2:continue
            groups[u+'|'+v].append([dx,dy,np.log(D/d)])
    rows={k:fit(v) for k,v in sorted(groups.items()) if len(v)>=10}
    stats=dict(images=len(objects),pairs=len(rows),modes=sum(map(len,rows.values())),
               observations=sum(len(v) for v in groups.values() if len(v)>=10))
    Path('modes.json').write_text(json.dumps(dict(stats=stats,rows=rows),separators=(',',':'))+'\n')
    print(stats,flush=True)
if __name__=='__main__':main()
