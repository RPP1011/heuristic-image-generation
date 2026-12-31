"""Freeze query RGB triples and noun-excluded reference distributions."""

from pathlib import Path

import cv2
import numpy as np
import orjson

from contours.support import trace
from contours.timing import events
from pigments.data import PANELS, WORDS
from pigments.data import ROOT as PRIOR
from pigments.observe import KEEP, NOUNS
from pigments.palette import swatches

from .generate import ROOT


def coordinates(rows):
    terms = {}
    for ev in events(rows, KEEP):
        w = "grey" if ev[0] == "gray" else ev[0]
        if w not in terms or ev[1] > terms[w][1]:
            terms[w] = ev
    box = {}
    for word, ev in terms.items():
        xy, w = trace(ev, "fit")
        p = (xy[np.searchsorted(np.cumsum(w), [0.25, 0.75])] * 64).astype(int) % 64
        box[WORDS.index(word)] = p
    return box


def panel(s):
    old = orjson.loads((PRIOR / (s + "-matches.json")).read_bytes())
    speech = orjson.loads(Path("cache", s, "test.json").read_bytes())
    ids = []
    terms = []
    xy = []
    rgb = []
    for k, a, b, _ in old:
        if not ids or k != ids[-1]:
            loc = coordinates(speech[k])
            im = cv2.imread(str(Path("cache", s, k + ".png")))
            im = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        for i, j in [(a, b), (b, a)]:
            anchor, t = loc[i]
            d = loc[j][1]
            pts = np.stack([anchor, t, d, (anchor + 32) % 64])
            ids.append(k)
            terms.append([i, j])
            xy.append(pts)
            rgb.append(im[pts[:, 1], pts[:, 0]])
    np.savez_compressed(ROOT / (s + ".npz"), ids=ids, terms=terms, xy=xy, rgb=rgb)


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with np.load(PRIOR / "fit.npz") as f:
        hist, terms, reject = f["hist"], f["terms"], f["noun_present"]
        assert f["nouns"].tolist() == NOUNS
    rows = [swatches(hist[~col], terms[~col])[1] for col in reject.T]
    np.savez_compressed(ROOT / "excluded.npz", nouns=NOUNS, vote=rows)
    for split in PANELS:
        panel(split)


if __name__ == "__main__":
    run()
