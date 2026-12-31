"""Fetch the public paired illustrations and evaluation prompts."""
from pathlib import Path
from urllib.request import urlopen,Request
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,time,shutil

def get(url):
    return urlopen(Request(url,headers={'User-Agent':'glaze-research/1.0'}),timeout=150)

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
    sources=dict()
    sources['draw.csv']='https://huggingface.co/datasets/sayakpaul/drawbench/resolve/9a5650ef674fce263b4217a2a523c4f64abc1ef8/DrawBench%20Prompts%20-%20Sheet1.csv'
    sources['color.txt']='https://raw.githubusercontent.com/Karine-Huang/T2I-CompBench/main/examples/dataset/color_val.txt'
    sources['fluent.zip']='https://codeload.github.com/microsoft/fluentui-emoji/zip/1ffb34c752ecf5d402f04cfb4b392c77f57c54bc'
    with ThreadPoolExecutor(8) as ex:hashes=dict(zip(sources,ex.map(job,sources.items())))
    p=Path('data.json')
    if p.exists():assert hashes==json.loads(p.read_text())
    else:p.write_text(json.dumps(hashes,indent=1)+'\n')
    print('DATA')
