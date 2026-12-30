"""Learn category-conditioned RGB fields from attributed training objects."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import base64,gzip,json,zipfile,hashlib,io,requests
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image
import cv2
cv2.setNumThreads(1)
SIZE=128
NAMES=["airplane","apple","backpack","banana","baseball bat","bear","bed","bench","bicycle","bird","book","broccoli","bus","cake","car","carrot","cat","cell phone","chair","clock","couch","cow","cup","dog","donut","elephant","fire hydrant","fork","giraffe","horse","hot dog","keyboard","knife","laptop","microwave","mouse","oven","pizza","sandwich","scissors","sheep","sink","skateboard","spoon","stop sign","suitcase","toaster","toilet","toothbrush","traffic light","train","truck","umbrella","vase","wine glass","zebra"]
CACHE=Path('cache')
LIC='https://creativecommons.org/licenses/by/2.0/'
def candidates():
    with zipfile.ZipFile('anno.zip') as z:
        d=json.load(z.open('annotations/instances_train2017.json'))
    images={r['id']:r for r in d['images'] if r['license']==4}
    cats={r['id']:r['name'] for r in d['categories'] if r['name'] in NAMES}
    rows=defaultdict(list)
    for r in d['annotations']:
        im=images.get(r['image_id'])
        if not im or r['iscrowd'] or r['category_id'] not in cats:continue
        x,y,w,h=r['bbox']
        if min(w,h)<30:continue
        edge=sum([x<2,y<2,x+w>im['width']-2,y+h>im['height']-2])
        r['image']=im
        rows[cats[r['category_id']]].append((r['area']*.22**edge,r))
    used=set()
    for name in NAMES:
        chosen=[]
        for _,r in sorted(rows[name],key=lambda p:-p[0]):
            if r['image_id'] in used:continue
            used.add(r['image_id'])
            chosen.append(r)
            if len(chosen)==16:break
        yield name,chosen

def fetch(r):
    im=r['image']
    code=im['flickr_url'].split('/')[-1].split('_')[0]
    meta=CACHE/(code+'.json')
    img=CACHE/im['file_name']
    try:
        if not meta.exists():
            res=requests.get('https://www.flickr.com/services/oembed/',
                params=dict(url='https://www.flickr.com/photos/anyone/'+code+'/',format='json'),timeout=9)
            res.raise_for_status()
            meta.write_bytes(res.content)
        obj=json.loads(meta.read_bytes())
        if not obj.get('author_name'):return
        if not img.exists():
            res=requests.get('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/'+im['file_name'],timeout=12)
            res.raise_for_status()
            img.write_bytes(res.content)
        raw=img.read_bytes()
        src=dict(image=im['id'],instance=r['id'],title=obj['title'],author=obj['author_name'],
                 url=obj['author_url'].rstrip('/')+'/'+code+'/',license=LIC,sha256=hashlib.sha256(raw).hexdigest())
        data=np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
        x,y,w,h=r['bbox']
        affine=np.array([[(SIZE-8)/w,0,4-x*(SIZE-8)/w],[0,(SIZE-8)/h,4-y*(SIZE-8)/h]])
        mask=np.zeros(data.shape[:2],np.uint8)
        for poly in r['segmentation']:
            cv2.fillPoly(mask,[np.rint(np.reshape(poly,(-1,2))).astype('i')],1)
        tile=lambda a:cv2.warpAffine(a,affine,(SIZE,SIZE))
        m=tile(mask)>0
        if m.sum()<200:return
        rgb=tile(data)
        valid=cv2.erode(m.astype('B'),np.ones((3,3),'B'))>0
        if valid.sum()<80:return
        rgb=rgb[tuple(distance_transform_edt(~valid,return_distances=False,return_indices=True))]
        return src,np.log(w/h),m,rgb
    except (ValueError,OSError,requests.RequestException,KeyError) as exc:
        if r['id']%20==0:print(str(exc)[:120])
        return

def groups(items):
    # Greedy disjoint triples, allowing mirror symmetry.
    for view in range(2):
        if len(items)<3:break
        m=np.stack([q[2] for q in items])
        d=np.array([q[1] for q in items])
        cost=np.stack([(m[:,None]!=b[None]).mean((2,3)) for b in (m,m[:,:,::-1])])
        rank=cost.min(0)+.19*abs(d[:,None]-d[None])
        tri=rank.argsort()[:,:3]
        i=np.take_along_axis(rank,tri,1).sum(1).argmin()
        group=[]
        for j in tri[i]:
            src,l,a,rgb=items[j]
            mirror=bool(cost[1,i,j]<cost[0,i,j])
            if mirror:a,rgb=a[:,::-1],rgb[:,::-1]
            group.append((dict(src,mirror=mirror),l,a,rgb))
        yield group
        items=[v for j,v in enumerate(items) if j not in tri[i]]

def register(group):
    src,d,m,x=map(list,zip(*group))
    m=np.asarray(m,'f');x=np.asarray(x,'f')
    grid=np.indices((SIZE,SIZE),dtype='f')[::-1].transpose(1,2,0)
    features=[]
    for a,c in zip(m,x):
        shade=cv2.cvtColor(c,cv2.COLOR_RGB2GRAY)
        features.append(cv2.GaussianBlur(a*(160+.37*shade),(7,7),1.6))
    f=np.asarray(features)
    offsets=[]
    for a in f:
        v=cv2.calcOpticalFlowFarneback(f.mean(0),a,None,.5,4,21,5,7,1.5,0)
        offsets.append(cv2.GaussianBlur(v,(11,11),3))
    fields=grid+np.clip(offsets-np.mean(offsets,0),-14,14)
    def warp(y):
        return np.stack([cv2.remap(a,g,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                         for a,g in zip(y,fields)])
    mask=warp(m).sum(0)>=1.5
    return src,np.exp(np.mean(d)),mask,warp(x),float(np.mean(np.abs(fields-grid)))

def encode(group):
    src,ratio,m,x,motion=register(group)
    # Principal direction in contributor space. Both endpoints obey the same simplex bounds.
    X=x[:,m].astype(float)
    a=(X-X.mean(0)).reshape(3,-1)
    v=np.linalg.eigh(a@a.T)[1][:,-1]
    v-=v.mean()
    if v[np.argmax(abs(v))]<0:v=-v
    v=v/(6*max(abs(v).max(),1e-9))
    w=np.stack([1/3-v,1/3+v])
    assert np.allclose(w.sum(1),1) and w.max()<=.500001 and w.min()>=.16666
    pair=np.einsum('ab,bnc->nac',w,X)
    flat=pair.reshape(len(pair),6).astype('f')
    cv2.setRNGSeed(7821)
    _,labels,table=cv2.kmeans(flat,min(len(flat),255),None,(3,9,.3),1,cv2.KMEANS_RANDOM_CENTERS)
    pal=np.rint(table).astype('B')
    im=np.zeros(m.shape,'B')
    im[m]=labels.ravel()+1
    reconstruction=pal[labels.ravel()].reshape(-1,2,3)
    # Minimum over the entire continuous interpolation interval, for each registered source.
    l,r=reconstruction.astype(float).transpose(1,0,2)
    t=np.clip(((X-l)*(r-l)).sum((1,2))/max(((r-l)**2).sum(),1e-9),0,1)
    rmse=np.sqrt(((X-l-t[:,None,None]*(r-l))**2).mean((1,2)))
    b64=lambda b:base64.b64encode(b.tobytes()).decode()
    return dict(sources=src,ratio=ratio,weights=w.tolist(),index=b64(im),palette=b64(pal),
                diagnostic=dict(min_rmse=rmse.min(),per_source=rmse.tolist(),t=t.tolist(),
                                pixels=int(m.sum()),motion=motion,quantization=np.sqrt(np.mean((pair-reconstruction)**2))))

def main():
    CACHE.mkdir(exist_ok=True)
    rows=dict(candidates())
    print('candidates',sum(map(len,rows.values())))
    result={}
    with ThreadPoolExecutor(9) as pool:
        futures={name:[pool.submit(fetch,r) for r in records] for name,records in rows.items()}
        for name,fs in futures.items():
            items=[f.result() for f in fs if f.result()]
            result[name]=[encode(g) for g in groups(items)]
            print(name,len(items),len(result[name]),flush=True)
    assert sum(map(len,result.values()))>=56
    raw=gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0)
    dest=Path('fields');dest.mkdir(exist_ok=True)
    for i,j in enumerate(range(0,len(raw),440000)):
        (dest/f'f{i:02d}.chunk').write_bytes(raw[j:j+440000])
    meta={n:[{k:v for k,v in row.items() if k not in ('index','palette')} for row in views]
          for n,views in result.items()}
    Path('sources.json').write_text(json.dumps(meta,indent=1)+'\n')
    print('DONE',len(raw))
if __name__=='__main__':main()
