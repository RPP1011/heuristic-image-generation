"""One randomly chosen catalog image per product, no two colorways of a product."""
import hashlib, io, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'shoe_generator'))
from prepare import CLASSES

def convert(raw):
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    im.thumbnail((60,60), Image.Resampling.LANCZOS)
    a=np.zeros((64,64),bool)
    x,y=(64-im.width)//2,(64-im.height)//2
    a[y:y+im.height,x:x+im.width]=np.asarray(im).min(2)<237
    return binary_closing(a)

def collect():
    paths={}
    with zipfile.ZipFile('ut-zap50k-images.zip') as z, ThreadPoolExecutor(6) as pool:
        rng=np.random.default_rng(1337)
        for name in sorted(z.namelist()):
            if not name.endswith('.jpg') or name.startswith('__'): continue
            for j,cat in enumerate(CLASSES):
                if '/'+cat+'/' in name:
                    key=Path(name).name.split('.')[0]
                    paths.setdefault(key,[]).append((name,j))
        keys=sorted(paths)
        rng.shuffle(keys)
        chosen=[paths[k][rng.integers(len(paths[k]))] for k in keys]
        masks=[]
        for i in range(0,len(keys),512):
            masks.extend(pool.map(convert,[z.read(n) for n,_ in chosen[i:i+512]]))
        masks=np.array(masks)
        valid=masks.sum((1,2))>=130
        split=np.array([int(hashlib.sha256(k.encode()).hexdigest(),16)%10 for k in keys],np.uint8)
        classes=np.array([j for _,j in chosen],np.uint8)
        print(len(masks),valid.sum(),np.bincount(classes[valid]),np.bincount(split[valid]),flush=True)
        np.savez_compressed('masks.npz',bits=np.packbits(masks[valid],axis=2),
                            split=split[valid],classes=classes[valid])
if __name__=='__main__': collect()
