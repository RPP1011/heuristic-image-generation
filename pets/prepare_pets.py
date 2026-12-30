"""Read the Oxford-IIIT Pet archives without extracting file paths."""
import io,tarfile,hashlib
from pathlib import Path
from xml.etree import ElementTree
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

def annotation():
    with tarfile.open('annotations.tar.gz') as stream:
        files={str(p.name):stream.extractfile(p).read() for p in stream if p.isfile() and not Path(p.name).name.startswith('.')}
    keys={}
    for name in ('trainval','test'):
        for line in files['annotations/'+name+'.txt'].decode().splitlines():
            if line and not line.startswith('#'):
                k,c,y,b=line.split()
                keys[k]=(int(y)-1,name=='test')
    return files,keys

def make(raw):
    name,mask,boxes,photo,y,test=raw
    m=np.array(Image.open(io.BytesIO(mask)))==1
    if not m.any():return None
    a=Image.fromarray(m.astype('uint8')*255)
    obj=a.crop(a.getbbox())
    obj.thumbnail((60,60),Image.Resampling.LANCZOS)
    frame=Image.new('L',(64,64))
    frame.paste(obj,((64-obj.width)//2,(64-obj.height)//2))
    full=np.asarray(frame)>127
    group=int(hashlib.sha256(name.encode()).hexdigest(),16)%5
    split=2 if test else int(group==0)
    portrait=None
    if boxes and not test:
        head=ElementTree.fromstring(boxes).find('object/bndbox')
        if head is not None:
            im=Image.open(io.BytesIO(photo)).convert('RGB')
            l,t,r,b=[int(head.find(k).text) for k in ('xmin','ymin','xmax','ymax')]
            # Keep a little context under the chin. This extra cue is confined to portraits.
            w=1.42*max(r-l,b-t)
            u=(l+r)/2; v=(t+b)/2+.065*w
            region=tuple(round(z) for z in (u-.5*w,v-.5*w,u+.5*w,v+.5*w))
            def crop(image):return np.asarray(image.crop(region).resize((64,64),Image.Resampling.LANCZOS))
            fg=crop(a)>115
            rgb=crop(im)
            if fg.sum()>450:portrait=(rgb,fg)
    return name,full,split,y,portrait

def main():
    files,keys=annotation()
    rows=[]
    with ThreadPoolExecutor(4) as pool,tarfile.open('images.tar.gz','r|gz') as z:
        batch=[]
        for p in z:
            k=Path(p.name).stem
            if k not in keys or not p.isfile() or not p.name.endswith('.jpg'):continue
            y,test=keys[k]
            m=files['annotations/trimaps/'+k+'.png']
            box=files.get('annotations/xmls/'+k+'.xml')
            photo=z.extractfile(p).read() if box and not test else None
            batch.append((k,m,box,photo,y,test))
            if len(batch)==256:
                rows.extend(pool.map(make,batch));batch=[]
        rows.extend(pool.map(make,batch))
    rows=sorted(r for r in rows if r is not None)
    names,masks,s,y,portraits=zip(*rows)
    assert len(set(names))==len(names)
    idx=[i for i,p in enumerate(portraits) if p is not None]
    rgb,heads=zip(*(portraits[i] for i in idx))
    print('listed',len(keys),'whole',len(rows),np.bincount(s),'portraits',len(idx),np.bincount(np.array(s)[idx]),flush=True)
    np.savez_compressed('whole.npz',bits=np.packbits(masks,axis=2),split=s,y=y,names=names)
    np.savez('portraits.npz',mask=heads,rgb=rgb,split=np.array(s)[idx],y=np.array(y)[idx],names=np.array(names)[idx])
if __name__=='__main__':main()
