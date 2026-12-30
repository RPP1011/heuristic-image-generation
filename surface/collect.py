"""Recreate the grammar product split, this time retaining appearance."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, io, sys, zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing
sys.path[:0]=[str(Path(__file__).resolve().parent.parent/'shoe_generator'),'shoe_generator']
from prepare import CLASSES

def convert(raw):
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    im.thumbnail((60,60), Image.Resampling.LANCZOS)
    a=np.full((64,64,3),255,np.uint8)
    x,y=(64-im.width)//2,(64-im.height)//2
    a[y:y+im.height,x:x+im.width]=np.asarray(im)
    return a,binary_closing(a.min(2)<237)

def main():
    paths={}
    with zipfile.ZipFile('ut-zap50k-images.zip') as z, ThreadPoolExecutor(4) as pool:
        rng=np.random.default_rng(1337)
        for name in sorted(z.namelist()):
            if not name.endswith('.jpg') or name.startswith('__'):continue
            for j,cat in enumerate(CLASSES):
                if '/'+cat+'/' in name:
                    paths.setdefault(Path(name).name.split('.')[0],[]).append((name,j))
        keys=sorted(paths)
        rng.shuffle(keys)
        chosen=[paths[k][rng.integers(len(paths[k]))] for k in keys]
        rgb=[]; masks=[]
        for i in range(0,len(keys),512):
            for a,b in pool.map(convert,[z.read(n) for n,_ in chosen[i:i+512]]):
                rgb.append(a); masks.append(b)
        masks=np.array(masks)
        valid=masks.sum((1,2))>=130
        split=np.array([int(hashlib.sha256(k.encode()).hexdigest(),16)%10 for k in keys],np.uint8)
        classes=np.array([j for _,j in chosen],np.uint8)
        print(valid.sum(),np.bincount(split[valid]),hashlib.sha256(np.packbits(masks[valid]).tobytes()).hexdigest(),flush=True)
        np.savez('real.npz',rgb=np.stack(rgb)[valid],mask=masks[valid],split=split[valid],classes=classes[valid])
if __name__=='__main__':main()
