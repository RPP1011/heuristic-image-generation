"""Build a text-indexed atlas of complete skeletons, nearby boxes and joint contacts."""
from collections import Counter,defaultdict
import numpy as np,zipfile,json,math,hashlib
from pathlib import Path
from plan import features,read

def main():
    with zipfile.ZipFile('anno.zip') as z:
        def load(stem):return json.load(z.open('annotations/'+stem+'_train2017.json'))
        pose=load('person_keypoints')
        labels=defaultdict(list)
        for p in pose['annotations']:
            if p['num_keypoints']<13:continue
            joints=np.array(p['keypoints']).reshape(17,3)[[0]+list(range(5,17))]
            if np.min(joints[:,2])==0:continue
            xy=joints[:,:2]
            trunk=np.linalg.norm(xy[1:3].mean(0)-xy[7:9].mean(0))
            size=max(np.ptp(xy,axis=0))
            if size<90 or trunk<.13*size or trunk>.65*size:continue
            if np.min(np.linalg.norm(xy[[1,2,3,4,7,8,9,10]]-xy[[3,4,5,6,9,10,11,12]],axis=1))<.014*size:continue
            labels[p['image_id']].append((p['area'],xy,trunk,size,int((joints[:,2]==2).sum())))
        del pose
        instances=load('instances')
        classes={r['id']:r['name'] for r in instances['categories']}
        objects=defaultdict(list)
        for r in instances['annotations']:
            i=r['image_id']
            if i not in labels or r['category_id']==1 or r['iscrowd'] or r['area']<90:continue
            objects[i].append((classes[r['category_id']],r['bbox']))
        del instances
        caps=load('captions')
        counts=defaultdict(Counter)
        for r in caps['annotations']:
            i=r['image_id']
            if i in labels:counts[i].update(t for cat in features(r['caption']) for t in cat)
        del caps
    order=sorted(labels)
    freq=Counter(t for i in order for t in counts[i])
    vocab={t:round(min(6.,math.log((1+len(order))/(1+n))),4) for t,n in sorted(freq.items()) if n>=5}
    poses=[]
    for i in order:
        _,xy,trunk,size,visible=max(labels[i],key=lambda v:v[0])
        base=xy[7:9].mean(0)
        points=(xy-base)/trunk
        props={}
        for name,(x,y,w,h) in objects[i]:
            box=np.array([x+w*.5,y+h*.5])
            # Nearest endpoint or pelvis in image coordinates. Ties favor center proximity.
            test=np.vstack([xy[5],xy[6],xy[11],xy[12],base,xy[0]])
            gap=np.linalg.norm(np.maximum(np.abs(test-box)-[w*.5,h*.5],0.),axis=1)
            dist=gap+.11*np.linalg.norm(test-box,axis=1)
            ix=int(dist.argmin())
            cost=float(dist[ix]/trunk)
            if cost>1.9 or max(w,h)>3.2*size:continue
            if name in props and cost>=props[name][0]:continue
            offset=(box-base)/trunk
            props[name]=[round(cost,4),ix,*offset.round(4).tolist(),round(max(w,h)/trunk,4)]
        words={t:n for t,n in sorted(counts[i].items()) if t in vocab}
        poses.append([i,visible,points.round(4).tolist(),words,props])
    archive=json.dumps(dict(idf=vocab,poses=poses),sort_keys=True,separators=(',',':')).encode()
    with zipfile.ZipFile('poses.zip','w') as z:
        z.writestr(zipfile.ZipInfo('atlas.json',date_time=(2020,1,1,0,0,0)),archive,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(len(poses),len(vocab),sum(len(r[-1]) for r in poses),len(archive),Path('poses.zip').stat().st_size)
    print(hashlib.sha256(archive).hexdigest(),'FITTED')
if __name__=='__main__':main()