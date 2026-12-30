from pathlib import Path
import json,hashlib,zipfile,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
import threading
root=Path('photos')
root.mkdir(exist_ok=True)
local=threading.local()
def download(a):
    path=root/(str(a['id'])+'.jpg')
    if path.exists():return
    for j in range(5):
        try:
            r=urllib.request.urlopen('https://s3.amazonaws.com/images.cocodataset.org/'+a['file'],timeout=16)
            buf=r.read()
            if not buf.startswith(b'\xff\xd8'):raise ValueError('invalid')
            tmp=path.with_suffix('.tmp');tmp.write_bytes(buf);tmp.replace(path);return
        except Exception as ex:
            if j==4:print('failed',a['id'],str(ex)[:60],flush=True)
            time.sleep(1+j)
def fetch(rows):
    with ThreadPoolExecutor(12) as pool:list(pool.map(download,rows))
    print(len(rows),sum((root/(str(a['id'])+'.jpg')).exists() for a in rows),flush=True)
if __name__=='__main__':fetch(json.loads(Path(sys.argv[1]).read_text()))
