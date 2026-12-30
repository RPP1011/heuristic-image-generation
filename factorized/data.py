"""Prepare the same split as shoe_generator, retaining material tags."""
import csv, hashlib, io, shutil, urllib.request, zipfile, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'shoe_generator'))
from prepare import CLASSES, transform

MATERIALS=['Patent','Suede / nubuck','Mesh','Textile','Leather','Synthetic / rubber','Other']
def group(raw):
    tags=set(raw.lower().split(';'))
    for j,test in enumerate(({'patent leather'}, {'suede','nubuck'}, {'mesh'},
            {'canvas','satin','cotton','nylon','polyester','wool','lace'},
            {'leather','full-grain leather','nappa','sheepskin'},
            {'synthetic','faux leather','rubber','eva'})):
        if tags & test: return j
    return 6

def get(name):
    file=Path('ut-zap50k-'+name+'.zip')
    if not file.exists():
        url='https://vision.cs.utexas.edu/projects/finegrained/utzap50k/'+file.name
        tmp=file.with_suffix('.tmp')
        with urllib.request.urlopen(url,timeout=120) as r,tmp.open('wb') as f:
            shutil.copyfileobj(r,f)
        with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
        tmp.replace(file)
    return zipfile.ZipFile(file)

def prepare():
    with get('data') as z:
        rows=csv.DictReader(io.StringIO(z.read('ut-zap50k-data/meta-data.csv').decode('latin1')))
        tags={row['CID']:group(row['Material']) for row in rows}
    assert len(tags)==50025
    with get('images') as z,ThreadPoolExecutor(6) as pool:
        for c,folder in enumerate(CLASSES):
            path=Path(f'factor_set{c}.npz')
            if path.exists():continue
            splits=[[],[],[]]
            for n in sorted(z.namelist()):
                if n.endswith('.jpg') and '/'+folder+'/' in n and not n.startswith('__'):
                    product=Path(n).name.split('.')[0]
                    bucket=int(hashlib.sha256(product.encode()).hexdigest(),16)%10
                    splits[max(0,bucket-7)].append(n)
            rng=np.random.default_rng(42)
            rgb,low,high,labels,counts=[],[],[],[],[]
            for j,(names,cap) in enumerate(zip(splits,[5000,600,600])):
                rng.shuffle(names)
                files=names[:cap]
                start=len(rgb)
                for n,pair in zip(files,pool.map(transform,[z.read(n) for n in files])):
                    if pair is None: continue
                    im,coarse,fine=pair
                    rgb.append(im)
                    labels.append(tags[Path(n).stem.replace('.','-')])
                    if j==0:low.append(coarse);high.append(fine)
                counts.append(len(rgb)-start)
            print(c,folder,counts,np.bincount(labels[:counts[0]],minlength=7),flush=True)
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez(f,rgb=rgb,fields=low,high=high,counts=counts,labels=labels)
            path.with_suffix('.tmp').replace(path)
if __name__=='__main__':prepare()
