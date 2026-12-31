"""Fetch the public evaluation prompts."""
from pathlib import Path
from urllib.request import urlopen,Request
from concurrent.futures import ThreadPoolExecutor
import zipfile,json,hashlib,time,shutil

def get(url):
    return urlopen(Request(url,headers={'User-Agent':'context-research/1.0'}),timeout=150)

def job(row):
    f,url=row
    for n in range(4):
        try:
            p=Path(f)
            if not p.exists():
                with get(url) as r,open(f+'.tmp','wb') as w:shutil.copyfileobj(r,w)
                Path(f+'.tmp').replace(p)
            with p.open('rb') as r:
                h=hashlib.sha256()
                while buf:=r.read(2**20):h.update(buf)
            print(f,h.hexdigest(),p.stat().st_size,flush=True)
            return h.hexdigest()
        except Exception as e:
            print(f,e,flush=True)
            time.sleep(3)
    raise RuntimeError(f)

if __name__=='__main__':
    assert job(('flickr.zip','https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip'))=='4992ddc8110e9aa49da5bf698522b0c8f11c448814a488584ee6bf040e5137e7'
    assert job(('complex.txt','https://raw.githubusercontent.com/Karine-Huang/T2I-CompBench/main/examples/dataset/complex_val.txt'))=='1b808018b8d9916db3d47d5aa2ef18377a3549a56901a474156f799824cdf3b4'
