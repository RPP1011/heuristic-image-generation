"""Fetch COCO panoptic annotations using verified byte ranges."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,urllib.request,time,re,zipfile
URL='https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip'
dest=Path('masks.zip')
def read(start,end):
    for i in range(5):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=90) as f:
                data=f.read()
                assert len(data)==end-start+1
                span=f.headers['Content-Range']
                assert span.startswith(f'bytes {start}-{end}/')
                return data,int(span.split('/')[-1])
        except Exception:
            if i==4:raise
            time.sleep(i+1)
_,n=read(0,99)
print(n,flush=True)
step=7000000
def block(start):
    return read(start,min(n,start+step)-1)[0]
digest=hashlib.sha256()
with ThreadPoolExecutor(10) as pool,dest.open('wb') as f:
    for data in pool.map(block,range(0,n,step)):
        f.write(data)
        digest.update(data)
assert digest.hexdigest()=='c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370'
print(digest.hexdigest(),flush=True)
with zipfile.ZipFile(dest) as z:
    print(z.namelist()[:10])
    for split in ('train','val'):
        folder='panoptic_'+split+'2017'
        for ext in ('zip','json'):
            name=next(x for x in z.namelist() if x.endswith('/'+folder+'.'+ext) or x==folder+'.'+ext)
            Path(folder+'.'+ext).write_bytes(z.read(name))
print('DONE')
