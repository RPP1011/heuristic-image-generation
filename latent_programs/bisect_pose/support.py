"""Swap whole arrays inside a pose, holding the ordinary text pipeline fixed."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from zipfile import ZipFile

import cv2

from affinity.edits import png
from claims import generate
from claims.paint import plan
from contours.generate import draw
from discovery.geometry import decode

from .inverse import record
from .motion import WORDS
from .scene import ROOT, SEED, prompt, uncolored
from .write import swap

CASES = ("zebra", "bird")
CODES = ["".join(t) for t in product("01", repeat=2)]


def solid(z):
    out = deepcopy(z)
    for g, rgb in zip(out["groups"][1:], [[24, 4, 5], [3, 8, 23]], strict=True):
        for p in g["parts"]:
            p.update(rgb=rgb, gain=[0, 0, 0])
    return out


def meta(w):
    modes = generate.vocabulary()[w]
    a = modes[0][0][..., 7] >= 16
    result = []
    for i in (0, 1):
        j = draw(w, SEED, i, modes)[0]
        b = modes[j][0][..., 7] >= 16
        result.append(
            {
                "index": j,
                "counts": [int(b.sum()), int(a.sum())],
                "same_grid_iou": float((a & b).sum() / (a | b).sum()),
            }
        )
    return result


def example(w):
    cv2.setNumThreads(1)
    base = uncolored(w, SEED)
    variants = {code: swap(w, base, code) for code in CODES}
    assert variants["00"] == plan(prompt(w), SEED)
    if w in CASES:
        variants["lower"] = swap(w, base, "11", (1,))
        for code in ["00", "11"]:
            variants["solid-" + code] = solid(variants[code])
        for code, z in variants.items():
            record(w + "-" + code, z)
    return w, meta(w), {k: png(decode(z)) for k, z in variants.items()}


def run():
    rows = {}
    with ZipFile(ROOT / "support.zip", "w") as f, ProcessPoolExecutor(2) as pool:
        for i, (w, stats, pictures) in enumerate(pool.map(example, WORDS)):
            rows[w] = stats
            for name, im in pictures.items():
                f.writestr(w + "/" + name + ".png", im)
            if i % 10 == 9:
                print(i + 1, flush=True)
    (ROOT / "support.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    run()
