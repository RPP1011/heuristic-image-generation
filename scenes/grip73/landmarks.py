"""Infer two-dimensional contact from annotated COCO landmarks and instance polygons."""
import re
import numpy as np,cv2 as cv
from collections import defaultdict
ALIASES={'person':'man woman child boy girl player surfer skier rider adult lady guy gentleman snowboarder skateboarder batter kid',
    'sports ball':'ball','dining table':'table','airplane':'plane','couch':'sofa',
    'refrigerator':'fridge','tv':'television','donut':'doughnut','bicycle':'bike','motorcycle':'motorbike',
    'cell phone':'phone cellphone mobile','tennis racket':'racket racquet','baseball bat':'bat','baseball glove':'glove',
    'wine glass':'glass','snowboard':'snow board','surfboard':'surf board','skis':'ski','tie':'necktie'}
def words(kind):
    if kind in ('surfboard','snowboard'):return [kind,ALIASES[kind]]
    return [kind]+ALIASES.get(kind,'').split()
def find(text,kind):
    return min((m.start() for w in words(kind) if (m:=re.search(r'\b'+w+r'\b',text,re.I))),default=-1)

def actors(data):
    out=defaultdict(list)
    for r in data['annotations']:
        if r.get('num_keypoints',0)<6:continue
        a=np.array(r['keypoints'],float).reshape(-1,3)
        shoulder=a[5:7];hips=a[11:13]
        if not shoulder[:,2].any() or not hips[:,2].any():continue
        mean=lambda x:x[x[:,2]>0,:2].mean(0)
        size=np.linalg.norm(mean(shoulder)-mean(hips))
        if size<22:continue
        pts=[('hand',int(i),tuple(a[i,:2])) for i in [9,10] if a[i,2]>0]
        pts+=[('foot',int(i),tuple(a[i,:2])) for i in [15,16] if a[i,2]>0]
        if hips[:,2].all():pts.append(('seat',11,tuple(mean(hips))))
        if pts:out[r['image_id']].append((float(size),pts))
    return out

def measure(person,r):
    size,pts=person
    x,y,w,h=r['bbox']
    if min(w,h)<4 or r.get('iscrowd') or not .07<max(w,h)/size<9:return None
    contours=[np.array(p,'f').reshape(-1,2) for p in r['segmentation'] if len(p)>=6]
    if not contours:return None
    scores=[]
    for label,index,(u,v) in pts:
        gap=max(0.,-max(cv.pointPolygonTest(c,(float(u),float(v)),True) for c in contours))/size
        # Prefer a proximal endpoint over a hip when equally near.
        score=gap+.022*np.hypot((u-x)/w-.5,(v-y)/h-.5)+.026*(label=='seat')
        scores.append((score,label,index,gap,u,v))
    _,role,j,gap,u,v=min(scores)
    if gap>.29:role='apart'
    return dict(role=role,joint=j,gap=round(gap,5),ratio=round(max(w,h)/size,5),
                x=round(abs((u-x)/w-.5),5),y=round((v-y)/h-.5,5))
