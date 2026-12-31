"""Build a pose-indexed library of observed human outlines, without photograph pixels."""
from pathlib import Path
import json,zipfile,numpy as np,cv2 as cv,hashlib
IDX=[0,*range(5,17)]
N=144
def read(split):
    with zipfile.ZipFile('anno.zip') as z:
        rows=json.load(z.open('annotations/person_keypoints_'+split+'2017.json'))['annotations']
    for r in sorted(rows,key=lambda q:q['id']):
        if r['iscrowd'] or r['num_keypoints']<13 or r['area']<2700 or not isinstance(r['segmentation'],list):continue
        k=np.array(r['keypoints']).reshape(-1,3)[IDX]
        if min(k[:,2])<1 or (k[:,2]==2).sum()<10:continue
        x,y,w,h=r['bbox']
        if min(w,h)<32 or max(w,h)<108:continue
        a=k[:,:2].astype(float)
        torso=np.linalg.norm(a[1:3].mean(0)-a[7:9].mean(0))
        if not .125<torso/max(h,w)<.55:continue
        def project(b):return (b-[x+w/2,y+h/2])*(N-10)/max(w,h)+N/2
        xy=project(a)
        mask=np.zeros((N,N),'uint8')
        for poly in r['segmentation']:
            if len(poly)<6:continue
            cv.fillPoly(mask,[np.rint(project(np.array(poly).reshape(-1,2))).astype('int32')],1)
        if not .066<mask.mean()<.55:continue
        missing=cv.distanceTransform(1-mask,cv.DIST_L2,3)
        xx,yy=np.clip(np.rint(xy).astype(int),0,N-1).T
        if (missing[yy,xx]>4).sum()>1:continue
        yield r['image_id'],r['id'],xy.astype('float32'),mask

def build():
    pool=list(read('train'))
    print('eligible',len(pool),flush=True)
    rng=np.random.default_rng(80367)
    ix=np.sort(rng.choice(len(pool),min(9500,len(pool)),replace=False))
    ids,ann,xy,m=zip(*(pool[i] for i in ix))
    np.savez_compressed('bodies.npz',ids=np.array(ids,'i'),annotations=np.array(ann,'i'),
                        xy=np.array(xy),masks=np.packbits(np.stack(m),axis=2))
    b=Path('bodies.npz').read_bytes()
    meta=dict(eligible=len(pool),masks=len(ids),images=len(set(ids)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    print(meta,flush=True)
    Path('bodyfit.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':build()
