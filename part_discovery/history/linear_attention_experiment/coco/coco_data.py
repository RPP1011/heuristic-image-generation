"""Prepare a public, captioned COCO subset on the worker."""
import json, io, os, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
import pyarrow.parquet as pq

def fetch(i):
    part='train' if i>=0 else 'validation'
    filename=f"{part}-{max(i,0):05d}-of-{40 if i>=0 else 2:05d}.parquet"
    path=Path(f'tr{i}.parquet')
    if not path.exists():
        url='https://huggingface.co/datasets/AKCIT/coco2017-captioning/resolve/main/data/'+filename
        urllib.request.urlretrieve(url,str(path)+'.tmp')
        os.rename(str(path)+'.tmp',path)
    print('downloaded',filename,flush=True)
    data=[];meta=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            im=Image.open(io.BytesIO(row['image']['bytes']))
            if min(im.size)<128: continue
            im.draft('RGB',(160,160))
            im=im.convert('RGB').resize((128,128),Image.Resampling.LANCZOS)
            data.append(np.asarray(im))
            meta.append([row['image_id'],row['captions']])
            if i<0 and len(data)==1000:break
        if i<0 and len(data)==1000:break
    Path(f'cap{i}.json').write_text(json.dumps(meta))
    np.save(f'p{i}.npy',np.stack(data))
    print('ready',filename,len(data),hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(fetch,[0,-1,1,2,3,4,5,6,7]))
