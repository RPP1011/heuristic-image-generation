"""Encode each credited training image as a set of separable, masked instances."""
import cv2 as cv,numpy as np,zipfile,json,io,re
from collections import Counter
from pathlib import Path
from photos import inventory
from plan import sha,save
BAN=r'\b(nude|naked|topless|lingerie|underwear|bathing|shirtless|bath|bikini|swimsuit|swimwear|unclothed|nudity|swimming|undressed|diaper|swimmer|breasts?|potty|bare|beachwear)\b'
STOP=set('of a in the an to very and or are is have some has his her your there this that on with for at by from it these they into being'.split())
def words(s):
    return set(re.findall('[a-z]+',s.lower()))-STOP
def build():
    records=inventory()
    assert sha(Path('pan.zip').read_bytes())=='c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370'
    with zipfile.ZipFile('pan.zip') as z:
        db=json.load(z.open('annotations/panoptic_train2017.json'))
        masks=zipfile.ZipFile(io.BytesIO(z.read('annotations/panoptic_train2017.zip')))
    cats={r['id']:r for r in db['categories']}
    ann={a['image_id']:a for a in db['annotations'] if a['image_id'] in records}
    captions={i:[] for i in records}
    with zipfile.ZipFile('anno.zip') as z:
        for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if r['image_id'] in records:captions[r['image_id']].append(r['caption'])
    count=Counter();rows=[]
    with zipfile.ZipFile('pieces.zip','w') as z:
        for i,r in sorted(ann.items()):
            ts=captions[i]
            if any(re.search(BAN,t,re.I) for t in ts):continue
            m=cv.imdecode(np.frombuffer(masks.read('panoptic_train2017/'+r['file_name']),np.uint8),1).astype('i')
            ids=m[:,:,2]+256*m[:,:,1]+65536*m[:,:,0]
            h,w=ids.shape
            things=sorted([s for s in r['segments_info'] if cats[s['category_id']]['isthing'] and not s['iscrowd']
                and s['area']>=max(140,.0015*w*h) and min(s['bbox'][2:])>=6],key=lambda s:-s['area'])[:16]
            if not things:continue
            buf=Path('photos',str(i)+'.jpg').read_bytes()
            assert sha(buf)==records[i]['sha256']
            im=cv.imdecode(np.frombuffer(buf,np.uint8),1)
            lab=np.zeros((h,w),np.uint8)
            items=[]
            for j,s in enumerate(things):
                kind=cats[s['category_id']]['name']
                mask=ids==s['id']
                x,y,b,d=s['bbox']
                crop=mask[y:y+d,x:x+b].astype('uint8')
                lengths=cv.connectedComponentsWithStats(crop)[2][1:,-1]
                if not len(lengths):continue
                a=int(mask.sum())
                # Record boundary truncation and fragmentation rather than discarding every partial view.
                edges=sum([x<=1,y<=1,x+b>=w-1,y+d>=h-1])
                mean=im[mask].mean(0)
                node=dict(kind=kind,idx=j+1,id=s['id'],rect=[x,y,b,d],area=a,cut=edges,
                     solid=round(float(lengths.max()/a),4),mean=mean.round(2).tolist())
                lab[mask]=j+1
                items.append(node)
            if not items:continue
            # The archive never contains pixels outside the eligible foreground.
            im[lab==0]=0
            ratio=min(1.,264/max(w,h));size=(round(w*ratio),round(h*ratio))
            small=cv.resize(im,size,interpolation=cv.INTER_AREA)
            alpha=cv.resize((lab>0).astype('f'),size,interpolation=cv.INTER_AREA)
            rgb=np.clip(small/np.maximum(.02,alpha[:,:,None]),0,255).astype('uint8')
            rgb[alpha<.05]=0
            ok,b=cv.imencode('.webp',rgb,[cv.IMWRITE_WEBP_QUALITY,70]);assert ok
            z.writestr(zipfile.ZipInfo(str(i)+'.webp'),b.tobytes())
            ok,b=cv.imencode('.png',lab,[cv.IMWRITE_PNG_COMPRESSION,9]);assert ok
            z.writestr(zipfile.ZipInfo(str(i)+'.png'),b.tobytes())
            count.update(t['kind'] for t in items)
            rows.append(dict(id=i,shape=[w,h],parts=items,words=dict(Counter(k for s in ts for k in sorted(words(s))))))
    save('pieces',rows)
    info=dict(photos=len(rows),instances=sum(count.values()),counts=count,bytes=Path('pieces.zip').stat().st_size,sha=sha(Path('pieces.zip').read_bytes()))
    print(info)
    save('extraction',info)
if __name__=='__main__':
    cv.setNumThreads(1)
    build()
