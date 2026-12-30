"""Learn local shape variation around automatically selected COCO masks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io,json,zipfile,base64
from pathlib import Path
import cv2
import numpy as np
import requests
from PIL import Image
from credits import credit
cv2.setNumThreads(1)
SIZE=256
ROOT=Path('cache')
ROOT.mkdir(exist_ok=True)

def read(split):
    with zipfile.ZipFile('anno.zip') as z:
        d=json.loads(z.read('annotations/instances_'+split+'2017.json'))
    images={r['id']:r for r in d['images']}
    names={r['id']:r['name'] for r in d['categories']}
    objects=defaultdict(list)
    for r in d['annotations']:
        if r['iscrowd'] or r['category_id']==1:continue
        x,y,w,h=r['bbox']
        if min(w,h)<20 or r['area']<1600:continue
        i=images[r['image_id']]
        touch=sum([x<2,y<2,x+w>i['width']-2,y+h>i['height']-2])
        r['im']=i
        r['touch']=touch
        objects[names[r['category_id']]].append(r)
    return objects

def raster(r,n):
    x,y,w,h=r['bbox']
    canvas=np.zeros((n,n),np.uint8)
    for shape in r['segmentation']:
        pts=(np.array(shape).reshape(-1,2)-[x,y])/[w,h]
        cv2.fillPoly(canvas,[np.round((.08+.84*pts)*(n-1)).astype('i')],1)
    return canvas

def descriptor(rows):
    M=np.array([raster(r,32) for r in rows])
    D=np.array([np.log(r['bbox'][2]/r['bbox'][3]) for r in rows])
    return M,D

def distance(M,D,m,d):
    errors=[]
    for target in [m,m[:,::-1]]:
        errors.append(np.mean(M!=target,(1,2))+.095*np.abs(D-d))
    return np.minimum(*errors),errors[0]>errors[1]

def shortlist(rows):
    # Favor large, connected, untruncated instances with common silhouettes.
    M,D=descriptor(rows)
    candidates=[j for j,r in enumerate(rows) if r['im']['license'] in [4,5]]
    quality=[]
    for j in sorted(candidates,key=lambda j:rows[j]['touch']*2-np.log(rows[j]['area']))[:160]:
        r=rows[j]
        err,flip=distance(M,D,M[j],D[j])
        k=min(24,len(rows)-1)
        density=np.partition(err,k)[k]
        cost=1.6*r['touch']+density*3+.13*min(3,len(r['segmentation'])-1)-.13*np.log(r['area'])
        quality.append((cost,j))
    ordered=[]
    while quality and len(ordered)<7:
        score,j=min(quality)
        ordered.append(j)
        dist,_=distance(M,D,M[j],D[j])
        quality=[(c+.28*np.exp(-dist[i]/.055),i) for c,i in quality if rows[i]['image_id']!=rows[j]['image_id']]
    return ordered

def download(r):
    name=r['im']['file_name']
    path=ROOT/name
    if not path.exists():
        for root in ['https://s3.amazonaws.com/images.cocodataset.org/train2017/','https://images.cocodataset.org/train2017/']:
            try:
                res=requests.get(root+name,timeout=12)
                res.raise_for_status()
                Image.open(io.BytesIO(res.content)).verify()
                path.write_bytes(res.content)
                return True
            except (requests.RequestException,OSError):pass
        return False
    return True

def tile(r):
    img=cv2.imread(str(ROOT/r['im']['file_name']))
    x,y,w,h=r['bbox']
    u,v=np.meshgrid((np.arange(SIZE,dtype='f')/(SIZE-1)-.08)/.84,(np.arange(SIZE,dtype='f')/(SIZE-1)-.08)/.84)
    rgb=cv2.remap(img,(x+w*u).astype('f'),(y+h*v).astype('f'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    mask=raster(r,SIZE)*255
    alpha=cv2.GaussianBlur(cv2.erode(mask,np.ones((2,2),np.uint8)),(3,3),.68)
    rgba=cv2.merge([*cv2.split(rgb),alpha])
    return base64.b64encode(cv2.imencode('.webp',rgba,[cv2.IMWRITE_WEBP_QUALITY,82])[1]).decode()

def field(m):
    sdf=cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    return np.clip(128+10*sdf,0,255).astype('uint8')

def basis(rows,j,M,D):
    # Estimate inverse maps from similar target silhouettes to this source.
    dist,flip=distance(M,D,M[j],D[j])
    ids=[k for k in np.argsort(dist) if rows[k]['image_id']!=rows[j]['image_id'] and rows[k]['touch']==0][:36]
    if len(ids)<8:ids=[k for k in np.argsort(dist) if k!=j][:36]
    origin=field(raster(rows[j],96))
    flows=[]
    for k in ids:
        m=field(raster(rows[k],96))
        if flip[k]:m=m[:,::-1].copy()
        f=cv2.calcOpticalFlowFarneback(m,origin,None,.5,3,21,4,7,1.5,0)
        f=cv2.resize(f,(12,12),interpolation=cv2.INTER_AREA)/95
        flows.append(f.ravel())
    X=np.array(flows)
    avg=X.mean(0)
    _,s,vh=np.linalg.svd(X-avg,full_matrices=False)
    std=s/np.sqrt(len(ids)-1)
    # Store a local mean and independent one-standard-deviation directions.
    modes=np.vstack([avg,vh[:5]*std[:5,None]])
    return dict(grids=np.round(2048*modes).astype(int).tolist(),neighbors=[rows[k]['id'] for k in ids],
                variance=round(float((s[:5]@s[:5])/max(s@s,1e-9)),4))

def main():
    train=read('train')
    print('train',sum(map(len,train.values())),len(train),flush=True)
    picks={k:shortlist(v) for k,v in sorted(train.items())}
    tasks=[train[k][j] for k,ix in picks.items() for j in ix[:3]]
    with ThreadPoolExecutor(12) as pool:
        results=list(pool.map(download,tasks))
    print('downloaded',sum(results),len(tasks),flush=True)
    data,refs={},{}
    for name,indices in picks.items():
        rows=train[name]
        M,D=descriptor(rows)
        bank=[]
        for j in indices:
            r=rows[j]
            if not download(r):continue
            im=r['im']
            key='obj'+str(r['id'])
            refs[key]=dict(image=im['file_name'],source=im['flickr_url'],license=im['license'],image_id=im['id'])
            bank.append(dict(id=key,texture=tile(r),ratio=round(float(np.exp(D[j])),4),
                             **basis(rows,j,M,D)))
            if len(bank)==3:break
        data[name]=bank
        print(name,len(bank),flush=True)
    Path('shapes.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    with ThreadPoolExecutor(5) as pool:
        refs=dict(pool.map(credit,refs.items()))
    Path('sources.json').write_text(json.dumps(refs,indent=1)+'\n')
    print('ready',len(refs),sum('author' in r for r in refs.values()))
if __name__=='__main__':main()
