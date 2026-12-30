"""Fetch the published annotation archive with integrity check."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,urllib.request,time
URL="https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
n=252907541
def get(start):
    end=min(n,start+6000000)-1
    for i in range(4):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=60) as f:
                data=f.read()
                assert len(data)==end-start+1
                return data
        except Exception:
            if i==3:raise
            time.sleep(1+i)
with ThreadPoolExecutor(9) as pool:
    blob=b''.join(pool.map(get,range(0,n,6000000)))
assert hashlib.md5(blob).hexdigest()=='f4bbac642086de4f52a3fdda2de5fa2c'
Path('anno.zip').write_bytes(blob)
print('DONE')
