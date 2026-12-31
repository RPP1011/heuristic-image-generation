"""Stream only training RGB, and keep extracted vectors in memory."""
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import cv2
import numpy as np

from .data import WORDS, SIZE, photos, localize, largest
from .regions import extract


def batched(fn, source, threads=2):
    with ThreadPoolExecutor(threads) as pool:
        while batch := list(islice(source,48)):
            yield from pool.map(fn,batch)


def example(row):
    uid,word,image,weak=row
    rgb,mask=localize(image,weak)
    obs=extract(rgb,mask)
    obs["id"]=uid
    return word,obs,rgb,mask


def prepare():
    start=time.monotonic()
    cv2.setNumThreads(1)
    banks=defaultdict(list)
    sums={w:np.zeros((SIZE,SIZE,4),np.float32) for w in WORDS}
    for i,(word,obs,rgb,mask) in enumerate(batched(example,photos(False))):
        banks[word].append(obs)
        sums[word][:,:,:3] += rgb*mask[:,:,None]
        sums[word][:,:,3] += mask
        if i%300==0:
            print("examples",i,"seconds",round(time.monotonic()-start,1),flush=True)
    averages={}
    for w,acc in sums.items():
        n=acc[:,:,3]
        mask=largest(n>=0.5*len(banks[w]))
        if not mask.any():
            mask=largest(n>=0.5*n.max())
        mean=(acc[:,:,:3]/np.maximum(1,n[:,:,None])).round().astype("uint8")
        averages[w]=extract(mean,mask.astype("uint8"))
    elapsed=time.monotonic()-start
    print("training features",sum(map(len,banks.values())),elapsed,flush=True)
    return banks,averages,elapsed


if __name__=="__main__":
    from .fit import fit
    fit(*prepare())
