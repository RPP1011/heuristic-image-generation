"""Post-fit checks. None of these estimates enter construction or the primary score."""
import json
import numpy as np
import cv2 as cv

from .plates import METHODS, WORDS, FRESH, OUT, CACHE
from .score import classify, features, grade, sketch


def frame(image):
    # Quick, Draw! origins are top-left. The pen matcher centers its canvas.
    # Normalize both sides to the same box using only observed ink.
    ink=255-image
    if not ink.max():
        return image
    x,y,w,h=cv.boundingRect((ink>=.2*ink.max()).astype("u1"))
    scale=113/max(w,h)
    m=np.float32([[scale,0,63.5-scale*(x+(w-1)/2)],[0,scale,63.5-scale*(y+(h-1)/2)]])
    return 255-cv.warpAffine(ink,m,(128,128))


def standardized():
    data=json.loads((CACHE/"test.json").read_text())
    gallery=np.stack([[features(frame(sketch(d))) for d in data[w]] for w in WORDS])
    result={}
    with np.load(CACHE/"renders.npz") as archive:
        for key in sorted(set(archive.files)-{"words"}):
            values=np.stack([features(frame(a)) for a in archive[key]])
            grades,_=grade(classify(values,gallery),np.arange(len(WORDS)))
            result[key]=dict(fresh=grades[-len(FRESH):].mean(0).tolist(),all=grades.mean(0).tolist())
    return result


def names():
    raw=json.loads((OUT/"guesses.json").read_text())
    clean=lambda w:w.lower().strip().replace("-"," ")
    scores={}
    for i,method in enumerate(METHODS):
        perm=np.random.default_rng(8191+i).permutation(len(FRESH))
        prediction={FRESH[j]:guess for j,guess in zip(perm,raw[method],strict=True)}
        hit={w:clean(prediction[w])==clean(w) for w in FRESH}
        scores[method]=dict(correct=sum(hit.values()),guesses=prediction,exact=hit)
    return scores


def run():
    cv.setNumThreads(1)
    results=dict(blind=names(),reframed=standardized())
    for k,record in results["blind"].items():
        print(k,record["correct"],"/",len(FRESH))
    print({k: np.round(v['fresh'],3).tolist() for k,v in results["reframed"].items()})
    (OUT/"checks.json").write_text(json.dumps(results,indent=1)+"\n")


if __name__=="__main__":
    run()
