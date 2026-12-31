"""Infer topology by votes across entire drawings. No single path supplies the output graph."""
import json
import sys
import time

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .pixels import CACHE, OUT, paths, raster, choose, descriptor, reflect


def align(clouds):
    models=[d.copy() for d in clouds]
    ends=np.cumsum([0]+[len(v) for v in clouds])
    for scale in (23,18,15,12,10,9,8):
        points=np.vstack(models)
        errors=[]
        shifts=[]
        for i,frame in enumerate(models):
            d,j=cKDTree(frame).query(points)
            d[ends[i]:ends[i+1]]=1e5
            errors.append(d)
            shifts.append(frame[j,:2]-points[:,:2])
        weights=np.exp(-.5*(np.stack(errors)/scale)**2)
        # A weak spring toward the observation prevents wholesale collapse.
        offset=np.sum(weights[:,:,None]*np.stack(shifts),axis=0)/(weights.sum(0)[:,None]+.9)
        for i,frame in enumerate(models):
            update=offset[ends[i]:ends[i+1]]
            # Smoothly spread compatible displacements around each junction.
            tree=cKDTree(clouds[i][:,:2])
            d,nb=tree.query(clouds[i][:,:2],k=min(12,len(frame)))
            w=np.exp(-.5*(d/10)**2)
            smoothed=(w[:,:,None]*update[nb]).sum(1)/w.sum(1)[:,None]
            frame[:,:2]+=.83*smoothed+.08*(clouds[i][:,:2]-frame[:,:2])
    return models


def vote(frames,cuts,ids):
    distances=[]
    for frame,ends in zip(frames,cuts):
        im=np.ones((256,256),np.uint8)
        polylines=[np.rint(frame[a:b,:2]).astype("i4") for a,b in zip(ends,ends[1:])]
        cv.polylines(im,polylines,False,0,1)
        distances.append(cv.distanceTransform(im,cv.DIST_L2,5))
    d=np.stack(distances)
    support=np.exp(-.5*(d/5.2)**2).mean(0)
    bands=np.uint8(support>=.33)*255
    bands=cv.morphologyEx(bands,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    parts=[]
    for arc in paths(bands):
        points=cv.approxPolyDP(arc.astype("f"),1.45,False).reshape(-1,2)
        u,v=np.rint(arc).astype(int).T
        # Require three different drawings supporting most sites in the arc.
        hit=(d[:,v,u]<=10).mean(1)
        source=[k for k,h in zip(ids,hit) if h>=.6]
        if len(source)>=3 and len(points)>1:
            parts.append(dict(points=np.rint(points).astype(int).tolist(),sources=source))
    return parts


def fit(images):
    graphs={i:r for i,x in enumerate(images) if (r:=paths(x))}
    ids=list(graphs)
    frames=[descriptor(p) for p in graphs.values()]
    anchor,order,flipped=choose(frames)
    # Remove the central drawing completely after selecting the neighboring pose.
    assert anchor not in order[:9]
    pick=order[:9]
    group=[ids[i] for i in pick]
    clouds=[reflect(frames[i]) if flipped[i] else frames[i] for i in pick]
    cuts=[np.cumsum([0]+list(map(len,graphs[k]))) for k in group]
    originals=vote(clouds,cuts,group)
    aligned=vote(align(clouds),cuts,group)
    config=dict(excluded=ids[anchor],neighbors=group,reflected=flipped[pick].tolist())
    return dict(**config,parts=aligned),dict(**config,parts=originals)


def run(dev):
    cv.setNumThreads(1)
    raw=json.loads((CACHE/("dev.json" if dev else "train.json")).read_bytes())
    outputs=[{},{}]
    start=time.perf_counter()
    for i,(word,drawings) in enumerate(raw.items()):
        for table,entry in zip(outputs,fit([raster(d) for d in drawings])):
            table[word]=entry
        if (i+1)%8==0:
            print(i+1,round(time.perf_counter()-start,2),flush=True)
    for method,table in zip(("consensus","unaligned"),outputs):
        path=CACHE/(method+"-dev.json") if dev else OUT/(method+".json")
        path.write_text(json.dumps(table,separators=(",",":"))+"\n")


if __name__=="__main__":
    run("--dev" in sys.argv)
