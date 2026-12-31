from urllib.request import urlopen,Request
from concurrent.futures import ThreadPoolExecutor
import os, time,hashlib
url='https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip'
size=252907541
step=4*1024**2
fd=os.open('anno.zip',os.O_WRONLY|os.O_TRUNC|os.O_CREAT)
def chunk(i):
 b=min(i+step,size)
 for j in range(6):
  try:
   with urlopen(Request(url,headers={'Range':f'bytes={i}-{b-1}'}),timeout=40) as res:
    assert res.status==206
    a=res.read();assert len(a)==b-i and os.pwrite(fd,a,i)==b-i
    return i
  except Exception:
   if j==5:raise
   time.sleep(j)
with ThreadPoolExecutor(16) as pool:
 for i in pool.map(chunk,range(0,size,step)):print(i,flush=True)
os.close(fd)
assert hashlib.sha256(open('anno.zip','rb').read()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
print('DONE')
