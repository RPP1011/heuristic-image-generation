"""Download deterministic vector prefixes. Ignore the game's recognition flags."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import requests,json,time,urllib.parse
from prompts import HELD,SEEN

ROOT=Path('drawings')
def digest(b):return sha256(b).hexdigest()
def download(url,size=None):
    headers={'Range':f'bytes=0-{size-1}'} if size else {}
    for i in range(6):
        try:
            with requests.get(url,headers=headers,stream=True,timeout=28) as res:
                res.raise_for_status()
                return b''.join(res.iter_content(65536)) if not size else res.raw.read(size)
        except requests.RequestException:
            if i==5:raise
            time.sleep(i+1)
def fetch(name):
    f=ROOT/(name+'.json')
    if not f.exists():
        url='https://storage.googleapis.com/quickdraw_dataset/full/simplified/'+urllib.parse.quote(name)+'.ndjson'
        for size in [262144,1048576]:
            lines=download(url,size).splitlines()[:-1]
            if len(lines)>=192:break
        assert len(lines)>=192,(name,len(lines))
        drawings=[json.loads(line)['drawing'] for line in lines[:192]]
        f.write_text(json.dumps(drawings,separators=(',',':')))
    return name,digest(f.read_bytes())

def main():
    ROOT.mkdir(exist_ok=True)
    names=download('https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt').decode().splitlines()
    names=[n.strip() for n in names if n.strip()]
    assert len(names)==345 and not set(HELD+SEEN)-set(names),set(HELD+SEEN)-set(names)
    with ThreadPoolExecutor(10) as pool:
        signatures={}
        for j,(name,h) in enumerate(pool.map(fetch,names)):
            signatures[name]=h
            if j%32==0:print(j,name,flush=True)
    z=ROOT/'wordnet.zip'
    if not z.exists():z.write_bytes(download('https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip'))
    manifest=dict(vectors=signatures,wordnet=digest(z.read_bytes()))
    out=Path('data_hashes.json')
    if out.exists():assert json.loads(out.read_text())==manifest
    out.write_text(json.dumps(manifest,indent=1)+'\n')
    print('DONE')
if __name__=='__main__':main()
