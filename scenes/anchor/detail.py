"""Encode masked fine luminance detail for the same 160 training donors."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from zipfile import ZipFile
import base64,cv2,gzip,hashlib,io,json,numpy as np,requests,time
cv2.setNumThreads(1)
CACHE=Path('cache')
SIDE=480

def main():
    CACHE.mkdir(exist_ok=True)
    donors=[p for v in json.loads(Path('../habitat/sources.json').read_text()).values() for p in v]
    ids={p['image'] for p in donors}
    masks=defaultdict(list)
    with ZipFile('anno.zip') as z:
        for r in json.load(z.open('annotations/instances_train2017.json'))['annotations']:
            if r['image_id'] in ids:
                assert not r['iscrowd']
                masks[r['image_id']].extend(r['segmentation'])
    def extract(p):
        i=p['image'];path=CACHE/f'{i:012d}.jpg'
        if not path.exists():
            for j in range(4):
                try:
                    resp=requests.get('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/'+path.name,timeout=20)
                    resp.raise_for_status()
                    assert hashlib.sha256(resp.content).hexdigest()==p['sha256']
                    path.write_bytes(resp.content)
                    break
                except requests.RequestException:
                    if j==3:raise
                    time.sleep(j+1)
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==p['sha256']
        full=np.array(Image.open(io.BytesIO(raw)).convert('L'))
        lum=cv2.resize(full,(SIDE,SIDE),interpolation=cv2.INTER_AREA).astype('f')
        mask=np.zeros(full.shape,np.uint8)
        for pts in masks[i]:
            cv2.fillPoly(mask,[np.rint(np.reshape(pts,(-1,2))).astype('i')],255)
        mask=cv2.resize(mask,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
        allowed=1-cv2.dilate((mask>0).astype('f'),np.ones((19,19),'B'))
        residual=(lum-cv2.GaussianBlur(lum,(0,0),2.25))*allowed
        data=np.clip(128+1.4*residual,0,255).round().astype('B')
        stream=io.BytesIO()
        Image.fromarray(data).save(stream,format='JPEG',quality=68,optimize=True)
        return i,base64.b64encode(stream.getvalue()).decode()
    with ThreadPoolExecutor(8) as pool:
        groups=dict(pool.map(extract,donors))
    assert len(groups)==160
    raw=gzip.compress(json.dumps(groups,separators=(',',':'),sort_keys=True).encode(),mtime=0)
    d=Path('detail');d.mkdir(exist_ok=True)
    for i,j in enumerate(range(0,len(raw),440000)):
        (d/f'h{i:02d}.chunk').write_bytes(raw[j:j+440000])
    print(len(raw),'DONE')
if __name__=='__main__':main()
