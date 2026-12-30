from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,urllib.request,hashlib,zipfile,random,time,cv2,numpy as np
D=Path('round8');work=D/'work';work.mkdir(exist_ok=True);(work/'jpg').mkdir(exist_ok=True)
root='https://s3.amazonaws.com/images.cocodataset.org/'
def fetch(row):
    path=work/'jpg'/row['file_name']
    for t in range(4):
        try:
            if not path.exists():
                data=urllib.request.urlopen(root+'unlabeled2017/'+row['file_name'],timeout=15).read()
                assert data[:2]==b'\xff\xd8'
                path.write_bytes(data)
            else:data=path.read_bytes()
            a=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            assert a is not None
            h=hashlib.sha256(data).hexdigest()
            if 'sha256' in row:assert h==row['sha256']
            return dict(id=row['id'],file_name=row['file_name'],sha256=h,license=row['license'],source=row.get('source',row.get('flickr_url')))
        except Exception as e:
            if t==3:print(row['id'],e,flush=True);raise
            time.sleep(1+t)
def main():
    if (D/'collection.json').exists():rows=json.loads((D/'collection.json').read_text())
    else:
        path=work/'info.zip'
        if not path.exists():urllib.request.urlretrieve(root+'annotations/image_info_unlabeled2017.zip',path)
        f=zipfile.ZipFile(path);rows=json.loads(f.read(f.namelist()[0]))['images']
        random.Random(8081).shuffle(rows);rows=rows[:2304]
        (work/'plan.json').write_text(json.dumps(rows))
    with ThreadPoolExecutor(24) as pool:
        queue=[pool.submit(fetch,q) for q in rows]
        for i,q in enumerate(as_completed(queue)):
            if i%100==0:print(i,len(rows),flush=True)
        rows=[q.result() for q in queue]
    assert len(set(q['sha256'] for q in rows))==len(rows)
    (D/'collection.json').write_text(json.dumps(rows,indent=1));print('verified',len(rows),flush=True)
if __name__=='__main__':main()
