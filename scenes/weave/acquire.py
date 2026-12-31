"""Materialize a small lazy subset of the train-only image bank with attribution."""
from plan import *
import requests,io,time,argparse
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
CACHE=Path('cache')
def filename(i):return CACHE/f'{i:012d}.jpg'
def get(r,replay=False):
    i=r['image']
    path=filename(i)
    CACHE.mkdir(exist_ok=True)
    meta=path.with_suffix('.json')
    if meta.exists() and path.exists():
        item=json.loads(meta.read_bytes())
        if sha(path.read_bytes())==item['sha256'] and (not replay or item['sha256']==r['sha256']):return item
    if replay:
        item=r
    else:
        assert r['license'] in (4,5)
        code=r['flickr'].split('/')[-1].split('_')[0]
        if not code.isnumeric():return
        res=requests.get('https://www.flickr.com/services/oembed/',params=dict(url='https://www.flickr.com/photos/anyone/'+code+'/',format='json'),timeout=10)
        res.raise_for_status()
        data=res.json()
        if not data.get('author_name') or not data.get('author_url'):return
        item=dict(image=i,title=data.get('title',''),author=data['author_name'],url=data['author_url'].rstrip('/')+'/'+code+'/',
                  license='https://creativecommons.org/licenses/'+('by' if r['license']==4 else 'by-sa')+'/2.0/')
    if not path.exists() or (replay and sha(path.read_bytes())!=r['sha256']):
        req=requests.get('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/'+path.name,timeout=20)
        req.raise_for_status()
        raw=req.content
        with Image.open(io.BytesIO(raw)) as pic:pic.verify()
        path.write_bytes(raw)
    digest=sha(path.read_bytes())
    if replay:assert digest==r['sha256']
    item['sha256']=digest
    meta.write_text(json.dumps(item))
    return item
def fetch(rows,replay=False):
    def safe(r):
        for j in range(3 if replay else 2):
            try:return get(r,replay)
            except requests.HTTPError as e:
                if e.response.status_code in (400,401,403,404,410):break
                time.sleep(1+j)
            except (requests.RequestException,ValueError,OSError):time.sleep(.5)
        if replay:raise RuntimeError('missing '+str(r['image']))
    with ThreadPoolExecutor(8) as pool:
        records={}
        for j,item in enumerate(pool.map(safe,rows)):
            if item:records[item['image']]=item
            if (j+1)%100==0:print('fetched',j+1,len(rows),'available',len(records),flush=True)
        return records
def select(slates,bank,n=5):
    rows={r['image']:r for r in bank}
    attempted=set()
    good={}
    groups=[v for s in slates for v in s.values()]
    while True:
        todo={}
        for entries in groups:
            have=sum(e['image'] in good for e in entries)
            if have>=n:continue
            candidates=[e['image'] for e in entries if e['image'] not in attempted]
            for i in candidates[:n-have]:todo[i]=rows[i]
        if not todo:break
        attempted.update(todo)
        good.update(fetch(list(todo.values())))
        print('pool',len(attempted),len(good),flush=True)
    # A single live query can have fewer than three indexed pictures.
    # Fill only from a fixed train-only list and mark all unmatched terms.
    empty=[]
    if any(sum(e['image'] in good for e in entries)<3 for entries in groups):
        order=sorted(rows,key=lambda i:sha(str(i).encode()))[:40]
        good.update(fetch([rows[i] for i in order if i not in attempted]))
        empty=[i for i in order if i in good]
        if len(empty)<3:raise RuntimeError('Not enough accessible sources')
    picked=[]
    for slate in slates:
        methods={}
        for m,entries in slate.items():
            v=[e for e in entries if e['image'] in good][:n]
            if len(v)<3:
                fallback=[dict(image=i,matches=[],score=0) for i in empty if i not in {e['image'] for e in v}]
                v.extend(fallback[:3-len(v)])
            methods[m]=v
        picked.append(methods)
    used={e['image'] for s in picked for entries in s.values() for e in entries}
    return picked,[good[i] for i in sorted(used)]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true')
    a=ap.parse_args()
    if a.live:
        picks,credits=select(read('slates'),read('bank'))
        save('picks',picks);save('credits',credits)
        print('used',len(credits))
    else:
        credits=read('credits')
        assert len(fetch(credits,True))==len(credits)
    print('READY')
