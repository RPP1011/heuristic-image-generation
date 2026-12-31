"""Evaluate frozen scene programs without changing or selecting models."""
import hashlib
import json
import time

import cv2
import numpy as np

from discovery.hidden import interval
from .data import OUT,WORDS,SIZE,BACKGROUND,photos,roster
from .fit import align
from .regions import describe,descriptors
from .render import renders
from .train import batched,example

METHODS=["full","average","alone","repeated","shift"]
STATS=["top1","top5","mrr"]
SHIFT=np.r_[np.roll(np.arange(64),-1),np.roll(np.arange(64,80),-1)]


def visual(rgb,mask):
    # Fixed features. Fractional cell occupancy, Lab color distribution and
    # spatial color means use the same pixel frame for queries and renders.
    hist=cv2.calcHist([cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)],[0,1,2],mask,[8,6,6],[0,256]*3)
    hist=hist.ravel()/max(1,hist.sum())
    image=rgb.copy()
    image[mask==0]=BACKGROUND
    shape=cv2.resize(mask.astype("f"),(16,16),interpolation=cv2.INTER_AREA)
    layout=cv2.resize(image.astype("f"),(8,8),interpolation=cv2.INTER_AREA)/255
    return shape,hist,layout


def similarity(bank,target):
    masks,colors,layouts=bank
    mask,hist,layout=target
    overlap=np.minimum(colors,hist).sum(-1)
    def score(m,rgb):
        iou=np.minimum(masks,m).sum((-2,-1))/np.maximum(1,np.maximum(masks,m).sum((-2,-1)))
        visual=1-np.abs(layouts-rgb).mean((-1,-2,-3))
        return iou*0.4+overlap*0.3+visual*0.3
    return np.maximum(score(mask,layout),score(mask[:,::-1],layout[:,::-1]))


def retrieval(scores,k):
    # Distribute a tied rank uniformly rather than preferring an early noun.
    n=int((scores>scores[k]).sum())
    tied=int((scores==scores[k]).sum())
    ranks=np.arange(n+1,n+tied+1)
    return [float((ranks<=1).mean()),float((ranks<=5).mean()),float((1/ranks).mean())]


def program_regions(program):
    parts=[]
    for row in program["full"]["parts"]:
        if row["support"]<2:
            continue
        mask=np.zeros((SIZE,SIZE),"uint8")
        contour=np.rint(np.array(row["path"])+row["pivot"]).astype("int32")
        cv2.fillPoly(mask,[contour],1)
        rgb=np.broadcast_to(np.asarray(row["rgb"]),(*mask.shape,3))
        part=describe(mask,rgb,mask.sum())
        if part:
            parts.append(part)
    return descriptors(parts)


def verify(word,row,observations):
    assert set(row["ids"])=={k for k,v in observations.items() if word in v}
    for i,p in enumerate(row["full"]["parts"]):
        ids=[r[0] for r in p["matches"]]
        assert row["anchor"] not in ids and set(ids)<=set(row["ids"])
        assert len(set(ids))==len(ids)==min(6,p["support"]-1)
        if p["parent"]!="subject":
            assert 0<int(p["parent"].split("_")[1])<=i and p["agree"]>=2


def score():
    cv2.setNumThreads(1)
    start=time.monotonic()
    frozen=json.loads((OUT/"freeze.json").read_bytes())
    def check():
        for path,sha in frozen.items():
            assert hashlib.sha256(open(path,"rb").read()).hexdigest()==sha,path
    check()
    train=roster(False)
    test=roster(True)
    assert set(train).isdisjoint(test)
    programs=json.loads((OUT/"programs.json").read_bytes())["programs"]
    for w,row in programs.items():
        verify(w,row,train)
    parts=[program_regions(programs[w]) for w in WORDS]
    assert min(map(len,parts))>0
    images=renders()
    prototypes=[visual(im[:,:,:3].copy(),(im[:,:,3]>0).astype("uint8"))
                for im in images.reshape(-1,SIZE,SIZE,4)]
    bank=[np.stack(values) for values in zip(*prototypes)]
    print("prototypes",len(prototypes),flush=True)
    observations={w:[] for w in WORDS}
    for w,obs,rgb,mask in batched(example,photos(True)):
        assert obs["id"] in test and w in test[obs["id"]]
        sims=similarity(bank,visual(rgb,mask)).reshape(len(WORDS),4)
        k=WORDS.index(w)
        values=[retrieval(col,k) for col in sims.T]+[retrieval(sims[SHIFT,0],k)]
        direct=descriptors(obs["regions"])
        reflected=descriptors(obs["regions"],True)
        matches=[]
        for idx in (k,SHIFT[k]):
            a=parts[idx]
            _,i,*_=align(a,(direct,reflected),np.ones(len(a)))
            matches.append(len(i)/len(a))
        observations[w].append(np.r_[np.asarray(values).ravel(),matches])
    check()
    assert sum(map(len,observations.values()))==634
    names=[m+"_"+stat for m in METHODS for stat in STATS]+["matched","shift_matched"]
    result=dict(columns=names,words={},queries=634,photos=len(test),fit_photos=len(train),
                program_sha256=frozen[str(OUT/"programs.json")])
    for w,rows in observations.items():
        result["words"][w]=dict(queries=len(rows),mean=np.mean(rows,axis=0).tolist())
    for key,words in [("all",WORDS),("original",WORDS[:64]),("lessons",WORDS[64:])]:
        matrix=np.array([result["words"][w]["mean"] for w in words])
        stats=matrix[:,:15].reshape(len(words),5,3)
        gains=stats[:,[0]]-stats[:,1:]
        bymethod=dict(zip(METHODS,interval(stats),strict=True))
        delta=dict(zip(METHODS[1:],interval(gains),strict=True))
        recurrence=interval(matrix[:,-2]-matrix[:,-1])
        result[key]=dict(mean=bymethod,gain=delta,matched=interval(matrix[:,-2:]),
                         match_gain=recurrence,queries=sum(len(observations[w]) for w in words),
                         pass_all=min(recurrence[1],delta["average"][0][1],delta["shift"][0][1])>0)
        print(key, json.dumps(result[key]),flush=True)
    result["seconds"]=round(time.monotonic()-start,2)
    (OUT/"results.json").write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    score()
