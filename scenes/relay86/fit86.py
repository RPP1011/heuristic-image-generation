"""Learn a gallery of relative pose, prop geometry and nearby body landmarks from training annotations."""
from collections import defaultdict
from pathlib import Path
import json,zipfile,hashlib
import numpy as np,cv2 as cv
from plan import save
IDX=[0,*range(5,17)]
N=32

def extract():
    assert hashlib.sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
    with zipfile.ZipFile('anno.zip') as z:
        db=json.load(z.open('annotations/person_keypoints_train2017.json'))
        actors=defaultdict(list)
        for a in db['annotations']:
            if a['iscrowd'] or a['area']<1500 or a['num_keypoints']<13:continue
            xy=np.array(a['keypoints'],float).reshape(-1,3)[IDX]
            if xy[:,2].min()<1 or (xy[:,2]==2).sum()<9:continue
            x,y,w,h=a['bbox'];d=max(w,h)
            if min(w,h)<24 or d<88:continue
            torso=np.linalg.norm(xy[1:3,:2].mean(0)-xy[7:9,:2].mean(0))
            if not .125<torso/d<.55:continue
            actors[a['image_id']].append((a['id'],np.array([x+w/2,y+h/2]),d,xy[:,:2],torso))
        del db
        db=json.load(z.open('annotations/instances_train2017.json'))
    props=defaultdict(list)
    for r in db['annotations']:
        i=r['image_id']
        if i not in actors or r['category_id']==1 or r['iscrowd'] or r['area']<95 or not isinstance(r['segmentation'],list):continue
        x,y,w,h=r['bbox'];d=max(w,h)
        if d<13 or min(w,h)<4:continue
        c=np.array([x+w/2,y+h/2])
        # Assign to the nearest plausible actor in size-normalized coordinates.
        def dist(t):
            a,center,D,xy,torso=t
            return np.linalg.norm(np.maximum(0,abs(xy-c)-[w/2,h/2]),axis=1).min()/D+.12*np.linalg.norm(center-c)/D
        actor=min(actors[i],key=dist)
        if dist(actor)>.92 or not .035<d/actor[2]<3.2:continue
        props[actor[0]].append((dist(actor),r,c,d))
    for i,people in sorted(actors.items()):
        for a,center,D,xy,torso in people:
            # Retain the nearest observation per category for this person.
            kept=set()
            for dist,r,c,d in sorted(props[a],key=lambda t:(t[0],t[1]['id'])):
                kind=r['category_id']
                if kind in kept:continue
                mask=np.zeros((N,N),'uint8')
                for part in r['segmentation']:
                    if len(part)<6:continue
                    pg=np.array(part).reshape(-1,2)
                    cv.fillPoly(mask,[np.rint((pg-c)/d*(N-2)+(N-1)/2).astype('i')],1)
                y,x=np.where(mask)
                if len(x)<15:continue
                points=(np.stack([x,y],1)-(N-1)/2)/(N-2)
                # The two extra points represent pelvis and shoulder center.
                body=np.vstack([xy,xy[7:9].mean(0),xy[1:3].mean(0)])
                delta=(points[None,:,:]*d+c-body[:,None,:])/D
                distances=(delta**2).sum(2)
                nearest=np.sqrt(distances.min(1))
                kept.add(kind)
                yield [i,a,r['id'],kind],np.r_[((xy-center)/D).ravel(),torso/D,(c-center)/D,d/D,r['bbox'][2]/d,r['bbox'][3]/d,nearest],np.packbits(mask)

def fit():
    keys,x,masks=zip(*extract())
    keys=np.array(keys,'i')
    z=np.array(x,'f')
    assert z.shape[1]==47 and np.isfinite(z).all()
    np.savez_compressed('actions.npz',keys=keys,geom=z,masks=np.stack(masks))
    info=dict(rows=len(keys),images=len(np.unique(keys[:,0])),people=len(np.unique(keys[:,1])),classes=len(np.unique(keys[:,3])),
        close=int((z[:,32:].min(1)<.095).sum()),sha=hashlib.sha256(Path('actions.npz').read_bytes()).hexdigest())
    print(info,flush=True);save('fit86',info)
if __name__=='__main__':fit()
