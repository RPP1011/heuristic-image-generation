"""Compress hand-labelled COCO stuff masks to vertical material histograms."""
from pathlib import Path
import json, zipfile, random, shutil
import numpy as np
import cv2
cv2.setNumThreads(1)

def extract(split,n):
    dst=Path(split+'.zip')
    with zipfile.ZipFile('masks.zip') as z:
        with z.open('annotations/panoptic_'+split+'2017.zip') as src, dst.open('wb') as out:
            shutil.copyfileobj(src,out)
        data=json.loads(z.read('annotations/panoptic_'+split+'2017.json'))
    classes={c['id']:c['name'] for c in data['categories'] if not c['isthing']}
    ids=sorted(classes)
    print(classes,flush=True)
    rows=sorted(data['annotations'],key=lambda r:r['image_id'])
    rand=random.Random(612)
    rand.shuffle(rows)
    kept=[]
    with zipfile.ZipFile(dst) as masks:
        for r in rows:
            stuff=[s for s in r['segments_info'] if s['category_id'] in classes]
            if not stuff:continue
            buf=masks.read('panoptic_'+split+'2017/'+r['file_name'])
            im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            b,g,red=cv2.resize(im,(48,48),interpolation=cv2.INTER_NEAREST).astype('i').transpose(2,0,1)
            label=(red+256*g+65536*b).reshape(6,-1)
            lookup={s['id']:ids.index(s['category_id']) for s in stuff}
            kinds,idx=np.unique(label,return_inverse=True)
            mat=np.array([lookup.get(k,len(ids)) for k in kinds])[idx].reshape(6,-1)
            votes=np.array([np.bincount(u,minlength=len(ids)+1)[:-1] for u in mat])
            if votes.sum()<48*48*.25:continue
            kept.append((r['image_id'],votes))
            if len(kept)%5000==0:print(split,len(kept),flush=True)
            if len(kept)>=n:break
    print('kept',len(kept),flush=True)
    np.savez_compressed(split+'.npz',ids=[k for k,v in kept],counts=np.array([v for k,v in kept],np.uint16),
                        names=[classes[k] for k in ids])
if __name__=='__main__':
    extract('val',5000)
    extract('train',32000)
