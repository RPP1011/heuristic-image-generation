"""Name-blind collection of local contrast features and stable intensity regions."""
import numpy as np,cv2,json,os
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
root=Path('round5')
work=root/'work'
def manifest():
    return json.loads((root/'manifest.json').read_text())
def data(split):
    return tuple(np.load(work/f'{split}_{kind}.npy',mmap_mode='r') for kind in ['images','boxes'])
@lru_cache(None)
def detectors():
    return cv2.SIFT_create(nfeatures=800,contrastThreshold=.045),cv2.MSER_create(6,64,44000,.22,.22)
def proposals(a):
    h,w=a.shape
    sf,ms=detectors()
    kps=sf.detect(a,None)
    # Use a limited number of distinct scale-space extrema, in response order.
    seen=set();loc=[]
    for p in sorted(kps,key=lambda p:-p.response):
        x,y=map(round,p.pt)
        k=(x//4,y//4)
        if k not in seen and p.size>=3.5:
            loc.append((x,y,p.size));seen.add(k)
            if len(loc)>=65:break
    # MSER yields generic stable region boxes, with no template or class information.
    _,regions=ms.detectRegions(a)
    proposals=[]
    for x,y,b,c in regions.astype(int):
        l=max(b,c)
        if 12<=l<=min(190,min(h,w)*.7) and min(b,c)>.29*l:
            proposals.append((x+b//2,y+c//2,round(1.45*l)))
    seen=set();bag=[]
    def add(x,y,s):
        s=2*round(s/2)
        if s<14 or s>min(min(h,w),260) or min(x,y,w-x,h-y)<s*.41:return False
        t=(round(x/(s*.16)),round(y/(s*.16)),round(3*np.log2(s)))
        if t in seen:return False
        seen.add(t);bag.append((x,y,s))
        return True
    # Evenly cover the size distribution of generic stable regions.
    proposals.sort(key=lambda a:-a[2])
    for j in range(4):
        for x,y,s in proposals[j::4]:
            add(x,y,s)
            if len(bag)>=70:break
        if len(bag)>=70:break
    for x,y,s in loc:
        for f in (2.4,4.6,8.5):
            add(x,y,round(f*s))
        if len(bag)>=180:break
    return bag[:180]
def generate(pair):
    j,i=pair
    a=cv2.imread(f'photos/{i}.jpg',cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    pts=proposals(a);pad=36
    b=cv2.copyMakeBorder(a,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
    imgs=np.empty((len(pts),40,40),'uint8');box=np.empty((len(pts),4),'i')
    for k,(x,y,s) in enumerate(pts):
        r=s//2
        p=b[y+pad-r:y+pad+r,x+pad-r:x+pad+r]
        assert p.shape==(s,s)
        imgs[k]=cv2.resize(p,(40,40),interpolation=cv2.INTER_AREA if s>40 else cv2.INTER_CUBIC)
        box[k]=[j,x,y,s]
    return imgs,box
def build():
    work.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for split,ids in manifest().items():
            out=list(pool.map(generate,enumerate(ids),chunksize=4))
            for kind,a in zip(['boxes','images'],[1,0]):
                v=np.concatenate([p[a] for p in out])
                tmp=work/f'{split}_{kind}.tmp.npy'
                np.save(tmp,v)
                tmp.replace(work/f'{split}_{kind}.npy')
            print(split,v.shape,flush=True)
if __name__=='__main__':build()
