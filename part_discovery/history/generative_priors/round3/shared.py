"""Round 3 protocol. Mask before all image-dependent feature operations."""
from encode_cpu import words,composite,matrix
from prequant import prequant
from reconstruct import target
from functools import lru_cache
import numpy as np,cv2,json,os
from pathlib import Path
SIZE=36
cache=Path('round3/work')
def cases(split):
    groups=json.loads(Path('groups.json').read_text())
    ids=groups[split] if split!='confirm' else groups['extra'][:160]
    rng=np.random.default_rng({'discover':6510,'validate':6511,'confirm':6512}[split])
    return [(i,int(y),int(x)) for i in ids for y,x in rng.integers(12,33,(4 if split=='discover' else 1,2))*3]
def bounds(y):
    return y*8//7,((y+SIZE)*8+6)//7
# Bounding footprint through resampling, central differences, pooling and 4x4 cell grouping.
def support():
    res=(matrix(192,168)>0).astype('f')
    cells=(matrix(168,56)>0).astype('f')
    grad=(np.abs(np.arange(168)[:,None]-np.arange(168))<=1).astype('f')
    dep=(cells@grad@res)>0
    return np.array([dep[j:j+4].any(0) for j in range(53)])
sup=support()
def axes(t):
    a,b=bounds(t)
    touched=sup[:,a:b].any(1)
    inside=~(sup[:,:a].any(1)|sup[:,b:].any(1))
    return touched,inside
def hidden(y,x):
    return axes(y)[1][:,None]&axes(x)[1][None,:]
def valid(y,x):
    return ~(axes(y)[0][:,None]&axes(x)[0][None,:])
@lru_cache(maxsize=3)
def source(i):
    a=cv2.imread('photos/'+str(i)+'.jpg',cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.resize(a,(192,192),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')
def encode(image,y,x):
    rgb=image.copy()
    rgb[slice(*bounds(y)),slice(*bounds(x))]=127
    z=prequant(rgb,168)
    a=words(rgb,168)
    b=composite(a)[0]
    v=valid(y,x)
    return dict(rgb=rgb,z=z,a=a,b=b,valid=v,valid_b=np.lib.stride_tricks.sliding_window_view(v,(5,5))[...,::2,::2].all((2,3)))
def load_case(i,y,x):
    path=cache/f'{i}_{y}_{x}.npz'
    if path.is_file():
        with np.load(path) as data:return dict(data)
    d=encode(source(i),y,x)
    cache.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f'.{os.getpid()}.npz')
    np.savez(tmp,**d);tmp.replace(path)
    return d
def make(p):
    load_case(*p)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        for j,_ in enumerate(pool.map(make,cases('validate')+cases('discover')+cases('confirm'),chunksize=4)):
            if j%100==0:print(j,flush=True)
