"""Additional blind naming diagnostic on rendered photograph programs and sketch controls."""
from .plates import CACHE, OUT, WORDS, FRESH, render_sheet
from .photos.data import SIZE, WORDS as PHOTO_WORDS
import json
import numpy as np
from PIL import Image

SETTINGS = ["gallery","alone","average","medoid"]

def lineup(k):
    return np.random.default_rng(32042+SETTINGS.index(k)).permutation(52 if k=="medoid" else 80)

def sheets():
    for method in SETTINGS:
        if method == "medoid":
            with np.load(CACHE/"renders.npz") as f:
                tiles=f["medoid"][-52:]
            n=26
        else:
            group=Image.open(OUT/"photos"/(method+".png"))
            tiles=[]
            for i in range(80):
                x,y=12+i%8*(SIZE+12),52+i//8*(SIZE+38)
                tiles.append(np.asarray(group.crop((x,y,x+SIZE,y+SIZE))))
            tiles=np.stack(tiles)
            n=20
        order=lineup(method)
        for j,idx in enumerate(range(0,len(order),n)):
            images=tiles[order[idx:idx+n]]
            render_sheet(images,list(map(str,range(idx+1,idx+n+1))),5 if n==20 else 7).save(
                CACHE/f"x{SETTINGS.index(method)}-{j}.png")

def tally():
    raw=json.loads((OUT/"extra-guesses.json").read_text())
    for k,guesses in raw.items():
        labels=FRESH if k=="medoid" else PHOTO_WORDS
        hit=[labels[i] == v.lower().strip().replace("-"," ") for i,v in zip(lineup(k),guesses,strict=True)]
        print(k,sum(hit),"/",len(hit))

if __name__=="__main__":
    sheets()
    if (OUT/"extra-guesses.json").exists():
        tally()
