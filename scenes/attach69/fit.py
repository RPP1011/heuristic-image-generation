"""Fit attachment locations and object scale relative to visible body landmarks."""
import json,zipfile,ijson,math,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from plan import read,save

def build():
    assert hashlib.sha256(Path('lvis.zip').read_bytes()).hexdigest()=='334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba'
    with zipfile.ZipFile('anno.zip') as z:
        pose=json.load(z.open('annotations/person_keypoints_train2017.json'))
    actors=defaultdict(list)
    for r in pose['annotations']:
        if r['num_keypoints']<7:continue
        v=np.asarray(r['keypoints']).reshape(-1,3)
        if not v[[5,6,11,12],2].all():continue
        xy=v[:,:2]
        s=np.linalg.norm(xy[5:7].mean(0)-xy[11:13].mean(0))
        if s<36:continue
        for j in [0,9,10]:
            if v[j,2]==0:continue
            x,y=xy[j]
            actors[r['image_id']].append((int(x),int(y),float(s),'head' if not j else 'hand'))
    del pose
    rows=defaultdict(list)
    def collect(r,kind):
        i=r['image_id']
        if i not in actors or r.get('iscrowd') or r['area']<40:return
        x,y,w,h=r['bbox'];d=max(w,h)
        if min(w,h)<5:return
        cx,cy=x+w/2,y+h/2
        best=None
        for u,v,s,a in actors[i]:
            size=d/s
            if not .095<size<(1.0 if a=='head' else 2.3):continue
            dx=(cx-u)/s;dy=(cy-v)/s
            gap=math.hypot(max(0,abs(dx)-w*.5/s),max(0,abs(dy)-h*.5/s))
            if gap>.24:continue
            if a=='head' and (abs(dx)>.42 or dy>.16 or dy<-.58):continue
            error=gap+.2*math.hypot(dx,dy)
            if not best or error<best[0]:best=(error,a,size,dx,dy,u,v)
        if not best:return
        err,a,size,dx,dy,u,v=best
        # Project a nearby wrist or nose onto the closest annotated outline segment.
        near=None
        for poly in r['segmentation']:
            if len(poly)<6:continue
            pts=np.reshape(poly,(-1,2))
            q=np.roll(pts,-1,axis=0)-pts
            p=pts+q*np.clip(((np.array([u,v])-pts)*q).sum(1)/np.maximum(1,(q*q).sum(1)),0,1)[:,None]
            ds=((p-[u,v])**2).sum(1)
            j=int(ds.argmin())
            if near is None or ds[j]<near[0]:near=(ds[j],p[j])
        if near is None:return
        px,py=near[1]
        rows[kind+'|'+a].append([i,size,abs(dx),dy,abs((px-cx)/w),(py-cy)/h])
    with zipfile.ZipFile('anno.zip') as z:
        a=json.load(z.open('annotations/instances_train2017.json'))
        classes={r['id']:r['name'] for r in a['categories']}
        for r in a['annotations']:
            if r['category_id']!=1:collect(r,classes[r['category_id']])
        del a
    print('COCO',len(actors),sum(map(len,rows.values())),flush=True)
    valid=set(map(int,read('names')))
    with zipfile.ZipFile('lvis.zip') as z:
        for r in ijson.items(z.open('lvis_v1_train.json'),'annotations.item',use_float=True):
            if r['category_id'] in valid:collect(r,'region'+str(r['category_id']))
    model={}
    for key,rr in sorted(rows.items()):
        if len(rr)<5:continue
        x=np.array(rr)[:,1:]
        model[key]=dict(n=len(rr),images=len({r[0] for r in rr}),q=np.percentile(x,[25,50,75],axis=0).round(5).tolist())
    save('anchors',model)
    save('fit_stats',dict(images=len(actors),observations=sum(map(len,rows.values())),groups=len(model),
          retained=sum(r['n'] for r in model.values())))
    print('FITTED',len(model))
if __name__=='__main__':build()
