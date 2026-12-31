from urllib.request import urlopen,Request
from concurrent.futures import ThreadPoolExecutor
import os, time,hashlib
url='https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip'
size=350264821
step=4*1024**2
fd=os.open('lvis.zip',os.O_WRONLY|os.O_TRUNC|os.O_CREAT)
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
assert hashlib.sha256(open('lvis.zip','rb').read()).hexdigest()=='334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba'
print('DONE')
