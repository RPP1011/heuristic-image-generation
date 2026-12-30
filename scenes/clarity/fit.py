"""Fit ordinal luminance fields, color quantiles and shape deformations from attributed objects."""
import base64,cv2,gzip,hashlib,io,json,requests,time,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image
cv2.setNumThreads(1)
N=128
CACHE=Path('cache')

def fetch(p):
    path=CACHE/('%012d.jpg'%p['image'])
    for i in range(5):
        if path.exists():break
        try:
            response=requests.get('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/'+path.name,timeout=20)
            response.raise_for_status()
            assert hashlib.sha256(response.content).hexdigest()==p['sha256']
            path.write_bytes(response.content)
        except requests.RequestException:
            if i==4:raise
            time.sleep(1+i)
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==p['sha256']
    return raw

def extract(p,r):
    assert r['image_id']==p['image'] and not r['iscrowd']
    pic=np.array(Image.open(io.BytesIO(fetch(p))).convert('RGB'))
    mask=np.zeros(pic.shape[:2],np.uint8)
    for poly in r['segmentation']:
        cv2.fillPoly(mask,[np.rint(np.reshape(poly,(-1,2))).astype('i')],1)
    x,y,w,h=r['bbox']
    mat=np.array([[120/w,0,4-x*120/w],[0,120/h,4-y*120/h]])
    m=cv2.warpAffine(mask,mat,(N,N))>0
    a=cv2.warpAffine(pic,mat,(N,N))
    if p['mirror']:a,m=a[:,::-1],m[:,::-1]
    inner=cv2.erode(m.astype('B'),np.ones((3,3),'B'))>0
    assert inner.sum()>50
    rgb=a[tuple(distance_transform_edt(~inner,return_indices=True,return_distances=False))][m].astype('f')
    lum=np.rint(rgb@np.array([.299,.587,.114])).astype(int)
    hist=np.bincount(lum,minlength=256)
    # Midranks keep flat regions flat. Zero outside the silhouette.
    ranks=(1+np.rint(254*(np.cumsum(hist)-.5*hist)/len(rgb))).astype('B')
    field=np.zeros((N,N),'B')
    field[m]=ranks[lum]
    # 32 learned conditional mean colors rather than copying spatial RGB values.
    palette=np.stack([z.mean(0) for z in np.array_split(rgb[np.argsort(lum,kind='stable')],32)])
    return m,field,palette,w/h

def profile(m):
    # Endpoints of horizontal chords, then vertical chords. Fall back to nearest occupied line.
    out=[]
    for a in (m,m.T):
        valid=np.where(a.any(1))[0]
        rows=a[valid[np.argmin(abs(np.arange(N)[:,None]-valid[None,:]),axis=1)]]
        out.append(np.stack([rows.argmax(1),N-1-rows[:,::-1].argmax(1)],axis=1).astype('f'))
    return np.array(out)

def encode(items):
    curves=np.stack([profile(x[0]) for x in items])
    target=curves.mean(0)
    out=[]
    for i,(m,field,pal,ratio) in enumerate(items):
        # Inverse sampling displacements approximate the transport to the group profile.
        shifts=[]
        for t,s in zip(target,curves[i]):
            u=np.clip((np.arange(N)-t[:,0,None])/np.maximum(10,t[:,1,None]-t[:,0,None]),0,1)
            d=s-t
            v=np.clip(d[:,0,None]*(1-u)+d[:,1,None]*u,-12,12)
            shifts.append(cv2.GaussianBlur(v,(0,0),8))
        grid=cv2.resize(np.stack([shifts[0],shifts[1].T],axis=2),(9,9),interpolation=cv2.INTER_AREA)
        out.append(dict(field=base64.b64encode(field.tobytes()).decode(),pixels=int(m.sum()),
                        palette=pal.round().astype(int).tolist(),ratio=round(ratio,5),
                        grid=np.rint(8*grid).astype(int).ravel().tolist()))
    return out

def main():
    CACHE.mkdir(exist_ok=True)
    src=json.loads(Path('../fusion/sources.json').read_text())
    allsrc=[p for v in src.values() for group in v for p in group['sources']]
    ids={p['instance'] for p in allsrc}
    assert len(ids)==len(allsrc)==336
    with zipfile.ZipFile('anno.zip') as z:
        rows={r['id']:r for r in json.load(z.open('annotations/instances_train2017.json'))['annotations'] if r['id'] in ids}
    out={}
    with ThreadPoolExecutor(8) as pool:
        tasks={p['instance']:pool.submit(extract,p,rows[p['instance']]) for p in allsrc}
        for name,vs in src.items():
            out[name]=[encode([tasks[q['instance']].result() for q in v['sources']]) for v in vs]
            print(name,flush=True)
    raw=gzip.compress(json.dumps(out,sort_keys=True,separators=(',',':')).encode(),mtime=0)
    d=Path('ranks');d.mkdir(exist_ok=True)
    for i,j in enumerate(range(0,len(raw),440000)):
        (d/f'r{i:02d}.chunk').write_bytes(raw[j:j+440000])
    print(len(raw),'DONE')
if __name__=='__main__':main()
