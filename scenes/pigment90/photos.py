"""Recover only the training photos in the existing credited manifest. Verify each byte hash."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from pathlib import Path
import hashlib,time,json,zipfile
def inventory():
    records={q['image']:q for f in ['sources','extra_sources'] for q in json.loads(Path(f+'.json').read_text())}
    with zipfile.ZipFile('anno.zip') as z:ids={q['id'] for q in json.load(z.open('annotations/captions_train2017.json'))['images']}
    assert set(records)<=ids
    return records
def get(q):
    i=q['image'];p=Path('photos',str(i)+'.jpg')
    for j in range(4):
        try:
            if p.exists():b=p.read_bytes()
            else:
                with urlopen(f'https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/{i:012d}.jpg',timeout=25) as f:b=f.read()
            if hashlib.sha256(b).hexdigest()!=q['sha256']:return i,'hash'
            p.write_bytes(b)
            return i,None
        except Exception as e:
            if j==3:return i,str(e)
            time.sleep(j+1)
if __name__=='__main__':
    items=inventory()
    print(len(items),'registered',flush=True)
    Path('photos').mkdir(exist_ok=True)
    failures=[]
    with ThreadPoolExecutor(10) as pool:
        for j,(k,r) in enumerate(pool.map(get,items.values())):
            if r:failures.append((k,r))
            if j%400==0:print(j,len(failures),failures[:2],flush=True)
    print('failures',len(failures),failures[:3])
    if failures:raise RuntimeError('Rerun to recover unavailable photos')
    print('PHOTOS')
