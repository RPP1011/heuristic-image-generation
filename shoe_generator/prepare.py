"""Group color variants with the same product ID before splitting."""
import io, zipfile, collections, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt, binary_closing
from concurrent.futures import ThreadPoolExecutor

def transform(raw):
    im=Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((60,60), Image.Resampling.LANCZOS)
    rgb=np.full((64,64,3),255,np.uint8)
    h,w=im.height, im.width
    y,x=(64-h)//2,(64-w)//2
    rgb[y:y+h,x:x+w]=np.asarray(im)
    mask=binary_closing(rgb.min(axis=-1)<237)
    if mask.sum()<130: return
    inside=edt(mask)
    outside,idx=edt(~(inside>1.01),return_indices=True)
    color=rgb[tuple(idx)]/255.
    sd=(inside-edt(~mask)).clip(-12,12)/12.
    fields=np.concatenate([sd[:,:,None],color],2)
    coarse=fields.reshape(16,4,16,4,4).mean((1,3)).astype("f")
    fine=fields.reshape(32,2,32,2,4).mean((1,3)).astype("f")
    return rgb,coarse,np.stack([fine[:,:,0],fine[:,:,1:].mean(2)])

def prepare():
    with zipfile.ZipFile("ut-zap50k-images.zip") as z, ThreadPoolExecutor(8) as pool:
        for c,folder in enumerate(CLASSES):
            fn=Path(f"set{c}.npz")
            if fn.exists(): continue
            splits=[[],[],[]]
            for n in sorted(z.namelist()):
                if n.endswith('.jpg') and '/'+folder+'/' in n and not n.startswith('__'):
                    group=Path(n).name.split('.')[0]
                    bucket=int(hashlib.sha256(group.encode()).hexdigest(),16)%10
                    splits[min(2,max(0,bucket-7))].append(n)
            rng=np.random.default_rng(42)
            counts=[]
            images=[]
            fields=[]
            high=[]
            for names,cap in zip(splits,[5000,600,600]):
                rng.shuffle(names)
                pairs=[p for p in pool.map(transform,[z.read(n) for n in names[:cap]]) if p is not None]
                counts.append(len(pairs))
                a,b,d=zip(*pairs)
                images.extend(a)
                if len(counts)==1:
                    fields.extend(b)
                    high.extend(d)
            print(c,folder,counts,flush=True)
            np.savez(fn,rgb=images,fields=fields,counts=counts,high=high)

CLASSES=["Shoes/Sneakers and Athletic Shoes","Shoes/Heels","Boots/Ankle","Sandals/Flat","Boots/Knee High","Shoes/Flats"]
if __name__=="__main__": prepare()
