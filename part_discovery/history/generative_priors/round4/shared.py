"""Shared data protocol. Run from the directory containing groups.json."""
import numpy as np, json
from pathlib import Path
from functools import lru_cache
ROOT=Path('round4')
WORK=ROOT/'work'
def ids(split):
    g=json.loads(Path('groups.json').read_text())
    return g['extra'][:160] if split=='confirm' else g[split]
def grids(split):
    return np.load(WORK/(split+'.npy'),mmap_mode='r')
def features(i):
    from round3.shared import source,prequant
    from round3.expand.run import expand
    src=source(i)
    z=prequant(src,168)
    return np.concatenate([z[...,62:65],expand(src,*np.indices((53,53)))[...,:9]],-1)
def build():
    from concurrent.futures import ProcessPoolExecutor
    WORK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for name in ('discover','validate','confirm'):
            x=np.stack(list(pool.map(features,ids(name),chunksize=4)))
            if name=='discover':
                mean=x.mean((0,1,2),dtype='d').astype('f')
                std=x.std((0,1,2),dtype='d').astype('f')
                np.savez(ROOT/'scale.npz',mean=mean,std=std)
            p=WORK/(name+'.tmp.npy')
            np.save(p,(x-mean)/std)
            p.replace(WORK/(name+'.npy'))
            print(name,x.shape,flush=True)
if __name__=='__main__':build()
