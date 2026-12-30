"""Build disjoint, height-specific context banks from COCO train2017."""
import base64, hashlib, json, runpy, shutil, sys, zipfile
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
sys.path[:0]=['../forms','..']
from fit import download,ROOT
from credits import credit
GROUPS=runpy.run_path('../settings/fit.py')['GROUPS']
N=len(GROUPS)
cv2.setNumThreads(1)

def crop(im,i):
    w=min(im['width'],int(im['height']*1.25))
    h=round(w*7/16)
    return [(im['width']-w)//2,round((im['height']-h)*i/2),w,h]

def labels(z,r,L):
    buf=z.read('panoptic_train2017/'+r['file_name'])
    b,g,a=cv2.imdecode(np.frombuffer(buf,np.uint8),1).astype('i').transpose(2,0,1)
    ids=a+256*g+65536*b
    out=np.zeros_like(ids,np.uint8)
    for s in r['segments_info']:
        if s['category_id'] in L:out[ids==s['id']]=L[s['category_id']]
    return out

def mine(ims,z,rows,L):
    candidates=defaultdict(list)
    for k,r in rows.items():
        im=ims[k]
        for s in r['segments_info']:
            j=L.get(s['category_id'])
            if j:candidates[j].append((s['area']/(im['width']*im['height']),k))
    ids=sorted({k for bucket in candidates.values() for a,k in sorted(bucket,reverse=True)[:225] if a>.08})
    print('masks',len(ids))
    options=defaultdict(list)
    for k in ids:
        grid=labels(z,rows[k],L)
        for i in range(3):
            x,y,w,h=crop(ims[k],i)
            sub=grid[y:y+h,x:x+w]
            hist=np.bincount(sub.ravel(),minlength=N+1)/sub.size
            if hist[0]>.24:continue
            for j in np.flatnonzero(hist[1:]>.20)+1:
                score=hist[j]**.5-2*hist[0]+.12*np.sqrt(hist[1:]).sum()+.1*min(w/448,1)
                options[i,int(j)].append((float(score),k))
    for bucket in options.values():bucket.sort()
    return options

def process(z,rows,L,k,im,i):
    path=ROOT/im['file_name']
    img=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    grid=labels(z,rows[k],L)
    assert grid.shape==img.shape[:2]
    x,y,w,h=crop(im,i)
    rgb=img[y:y+h,x:x+w].copy()
    sub=grid[y:y+h,x:x+w].copy()
    # Remove void, unmapped and foreground pixels, also erode the retained
    # region to avoid borrowing the edges of removed objects.
    ok=cv2.erode((sub>0).astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
    _,index=cv2.distanceTransformWithLabels((~ok).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.empty((ok.sum()+1,3),np.uint8)
    lut[index[ok]]=rgb[ok]
    patch=cv2.resize(lut[index],(448,196),interpolation=cv2.INTER_AREA)
    hist=[]
    for row in np.array_split(sub,4):
        v=np.bincount(row.ravel(),minlength=N+1)[1:]
        hist.append((v/max(1,v.sum())).round(4).tolist())
    edges=[cv2.resize(patch[t:t+18,:,::-1],(8,1),interpolation=cv2.INTER_AREA).ravel().tolist() for t in [26,152]]
    b=cv2.imencode('.webp',patch,[cv2.IMWRITE_WEBP_QUALITY,79])[1]
    return dict(id=k,box=[x,y,w,h],rows=hist,edges=edges,filled=round(float(1-ok.mean()),5),
                bytes=base64.b64encode(b).decode())

def main():
    with zipfile.ZipFile('anno.zip') as f:
        ims={r['id']:r for r in json.loads(f.read('annotations/captions_train2017.json'))['images']
             if r['license'] in (4,5) and min(r['width'],r['height'])>=300}
    with zipfile.ZipFile('masks.zip') as f:
        if not Path('train.zip').exists():
            with f.open('annotations/panoptic_train2017.zip') as a, open('train.zip','wb') as b:
                shutil.copyfileobj(a,b)
        d=json.loads(f.read('annotations/panoptic_train2017.json'))
    L={s['id']:i for s in d['categories'] if not s['isthing']
       for i,v in enumerate(GROUPS.values(),1) if s['name'] in v.split()}
    rows={r['image_id']:r for r in d['annotations'] if r['image_id'] in ims}
    del d
    with zipfile.ZipFile('train.zip') as z:
        opts=mine(ims,z,rows,L)
        blocked={r['image_id'] for f in ['credits.json','source_info.json']
                 for r in json.loads(Path(f).read_text()).values() if 'image_id' in r}
        used=set(blocked)
        chosen=[]
        for rep in range(6):
            for i,j in sorted(opts,key=lambda key:len(opts[key])):
                bucket=opts[i,j]
                while bucket:
                    score,k=bucket.pop()
                    if k in used:continue
                    used.add(k)
                    chosen.append((k,i,j))
                    break
        print('candidates',len(chosen),'blocked',len(blocked))
        def get(t):
            k,i,j=t
            return download(dict(im=ims[k]))
        with ThreadPoolExecutor(10) as ex:valid=list(ex.map(get,chosen))
        levels=[[],[],[]]
        refs={}
        for (k,i,j),success in zip(chosen,valid):
            if not success:continue
            im=ims[k]
            r=process(z,rows,L,k,im,i)
            r['category']=list(GROUPS)[j-1]
            levels[i].append(r)
            refs[str(k)]=dict(image_id=k,image=im['file_name'],source=im['flickr_url'],license=im['license'],
                         sha256=hashlib.sha256((ROOT/im['file_name']).read_bytes()).hexdigest())
        print('downloads',len(refs))
    with ThreadPoolExecutor(10) as ex:refs=dict(ex.map(credit,refs.items()))
    db=dict(names=list(GROUPS),levels=levels,credits=refs)
    stats=dict(sizes=[len(rows) for rows in levels],material=[Counter(b['category'] for b in level) for level in levels],
               filled=np.mean([b['filled'] for level in levels for b in level]),attributed=sum('author' in c for c in refs.values()),
               unique=len(refs),licenses=Counter(v['license'] for v in refs.values()),excluded=len(blocked))
    print(stats)
    assert len(refs)==sum(stats['sizes']) and min(stats['sizes'])>40
    Path('bands.json').write_text(json.dumps(db,separators=(',',':')))
    Path('bank.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':main()
