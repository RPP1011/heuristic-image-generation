"""Render indexes, neutral numbering for free naming and matched control images."""
from collections import defaultdict
import json
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fetch import DEVELOPMENT, FRESH, CACHE, OUT
from .score import sketch

WORDS=DEVELOPMENT+FRESH
METHODS=["pixels","strokes","consensus","unaligned"]


def load(method):
    images=np.fromfile(CACHE/(method+".gray"),dtype="u1").reshape(-1,128,128)
    order=json.loads((CACHE/(method+".order")).read_text())
    assert len(images)==len(order)==len(WORDS) and set(order)==set(WORDS)
    return np.stack([images[order.index(word)] for word in WORDS])


def render_sheet(images, labels, cols, size=128, pad=8):
    rows=(len(images)+cols-1)//cols
    w,h=size+pad,size+27
    sheet=Image.new("RGB",(w*cols+pad,h*rows+pad),"#e9efed")
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("../docs/fonts/OpenSans-Bold.ttf",14)
    for i,(ink,caption) in enumerate(zip(images,labels,strict=True)):
        x,y=pad+(i%cols)*w,pad+(i//cols)*h
        sheet.paste(Image.fromarray(ink).resize((size,size)),(x,y))
        draw.text((x+size/2,y+size+10),caption,font=font,fill="#173f40",anchor="mm")
    return sheet


def anonymous(method):
    images=load(method)[len(DEVELOPMENT):]
    code=METHODS.index(method)
    order=np.random.default_rng(8191+code).permutation(len(FRESH))
    for j in range(2):
        labels=[str(i+1) for i in range(26*j,26*j+26)]
        render_sheet(images[order[26*j:26*j+26]],labels,7).save(CACHE/f"panel{code}{j}.png")


def build():
    datasets={m:load(m) for m in METHODS}
    train=json.loads((CACHE/"train.json").read_bytes())
    controls=defaultdict(list)
    programs={m:json.loads((OUT/(m+".json")).read_bytes()) for m in METHODS}
    for i,word in enumerate(WORDS):
        tiles=np.stack([sketch(item) for item in train[word]])
        features=np.stack([cv.resize(cv.GaussianBlur(255-a,(0,0),4),(32,32),interpolation=cv.INTER_AREA)
                           for a in tiles]).reshape(len(tiles),-1).astype(float)
        features/=np.maximum(1,np.linalg.norm(features,axis=1)[:,None])
        medoid=int(np.argmax(features@features.mean(0)))
        controls["medoid"].append(tiles[medoid])
        controls["average"].append(tiles.mean(0).round().astype("u1"))
        for method in ("strokes","pixels"):
            anchor=programs[method][word]["anchor"]
            controls[method+"_anchor"].append(tiles[anchor])
        # Cross-check provenance and control identity without test access.
        for method in ("unaligned","consensus"):
            p=programs[method][word]
            assert p["excluded"]==programs["pixels"][word]["anchor"] and p["excluded"] not in p["neighbors"]
            assert all(set(row["sources"])<=set(p["neighbors"]) for row in p["parts"])
        assert programs["unaligned"][word]["neighbors"]==programs["consensus"][word]["neighbors"]
    datasets.update({k:np.stack(v) for k,v in controls.items()})
    np.savez_compressed(CACHE/"renders.npz",words=np.asarray(WORDS),**datasets)
    for method in METHODS:
        render_sheet(datasets[method],WORDS,8).save(OUT/(method+".png"))
        anonymous(method)
    print("wrote",list(datasets),len(WORDS))


if __name__=="__main__":
    if len(sys.argv)>1:
        anonymous(sys.argv[1])
    else:
        build()
