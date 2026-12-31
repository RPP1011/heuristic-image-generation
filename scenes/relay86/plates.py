"""Build a training bank of masked scenery from credited COCO photographs."""
import zipfile,json,hashlib,io
from pathlib import Path
from collections import Counter
import numpy as np,cv2 as cv
from photos import inventory
N=160
def save(k,d):Path(k+'.json').write_text(json.dumps(d,sort_keys=True,separators=(',',':'))+'\n')
def fit():
    cv.setNumThreads(1)
    credits=inventory()
    assert hashlib.sha256(Path('pan.zip').read_bytes()).hexdigest()=='c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370'
    with zipfile.ZipFile('pan.zip') as z:
        a=json.load(z.open('annotations/panoptic_train2017.json'))
        masks=zipfile.ZipFile(io.BytesIO(z.read('annotations/panoptic_train2017.zip')))
    labels={q['id']:q['name'] for q in a['categories']}
    stuff={q['id'] for q in a['categories'] if not q['isthing']}
    ann={q['image_id']:q for q in a['annotations'] if q['image_id'] in credits}
    with zipfile.ZipFile('anno.zip') as z:
        captions=json.load(z.open('annotations/captions_train2017.json'))['annotations']
    words={i:[] for i in credits}
    from fit import tokens
    for q in captions:
        if q['image_id'] in words:words[q['image_id']].extend(sorted(tokens(q['caption'])))
    rows=[];assets={}
    for i,q in sorted(ann.items()):
        data=masks.read('panoptic_train2017/'+q['file_name'])
        m=cv.imdecode(np.frombuffer(data,np.uint8),1).astype('i')
        ids=m[:,:,2]+m[:,:,1]*256+m[:,:,0]*65536
        h,w=ids.shape
        grid=np.zeros((h,w),'uint8');actors=[]
        for s in q['segments_info']:
            k=s['category_id']
            if k in stuff:grid[ids==s['id']]=k
            elif s['area']>.005*h*w and not s.get('iscrowd'):
                x,y,b,d=s['bbox']
                actors.append([labels[k],round((x+b/2)/w,4),round((y+d)/h,4),round(max(b/w,d/h),4),round(s['area']/(h*w),5)])
        valid=cv.erode((grid!=0).astype('uint8'),np.ones((9,9),'uint8'))
        keep=cv.resize(valid.astype('f'),(N,N),interpolation=cv.INTER_AREA)>.9999
        if keep.mean()<.42:continue
        if i%100==0:print('bank',i,len(rows),flush=True)
        b=Path('photos',str(i)+'.jpg').read_bytes()
        assert hashlib.sha256(b).hexdigest()==credits[i]['sha256']
        pic=cv.imdecode(np.frombuffer(b,np.uint8),1)
        assert pic.shape[:2]==grid.shape
        im=cv.resize(pic,(N,N),interpolation=cv.INTER_AREA)
        im[~keep]=0
        # Erase unassigned and foreground pixels *before* compression.
        ok,buf=cv.imencode('.webp',im,[cv.IMWRITE_WEBP_QUALITY,66]);assert ok
        ok,alpha=cv.imencode('.png',keep.astype('uint8')*255,[cv.IMWRITE_PNG_COMPRESSION,9]);assert ok
        assets[i]=[buf.tobytes(),alpha.tobytes()]
        reg=cv.resize(grid,(N,N),interpolation=cv.INTER_NEAREST)
        reg[~keep]=0
        mass=np.bincount(reg.ravel(),minlength=256)/(N*N)
        areas={labels[j]:round(float(mass[j]),4) for j in sorted(stuff) if mass[j]>.008}
        # Compute a horizontal split that explains the material change across rows.
        blocks=reg.reshape(20,-1)
        mat=np.stack([np.bincount(row,minlength=256) for row in blocks]).astype(float)
        mat[:,0]=0
        sums=np.cumsum(mat,axis=0);u=sums[3:16];v=sums[-1]-u
        contrast=(u*u).sum(1)/(u.sum(1)+1)+(v*v).sum(1)/(v.sum(1)+1)
        cut=int(np.argmax(contrast-22*(np.arange(13)-6)**2))+4
        score=float(keep.mean())+.06*min(4,len(areas))+.04*bool(actors)
        rows.append(dict(id=i,coverage=round(float(keep.mean()),4),cut=round(cut/20,3),area=areas,actors=sorted(actors,key=lambda a:-a[-1])[:6],words=dict(Counter(words[i])),quality=round(score,5)))
    # Retain uncommon surfaces, along with a range of coverage levels.
    freq=Counter(x for r in rows for x in r['area'])
    def value(r):
        return r['quality']+.13*sum(np.sqrt(a*len(rows)/freq[k]) for k,a in r['area'].items())+.21*((r['id']*7187)%1009/1009)
    pool=sorted(rows,key=lambda r:(-value(r),r['id']))[:1350]
    with zipfile.ZipFile('plates.zip','w') as z:
        for r in pool:
            i=r['id']
            for suffix,b in zip(['webp','png'],assets[i]):z.writestr(zipfile.ZipInfo(str(i)+'.'+suffix),b)
    info=dict(source_count=len(credits),eligible=len(rows),n=len(pool),size=Path('plates.zip').stat().st_size,materials=len(set(t for q in pool for t in q['area'])))
    print(info,flush=True)
    save('plate_fit',info)
    save('plates',pool)
if __name__=='__main__':fit()
