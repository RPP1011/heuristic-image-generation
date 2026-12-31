"""Sufficient statistics for a small RGB-only reconstruction fit."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from discovery.geometry import decode, scene

from .ceiling import surface
from .data import CACHE, OUT, targets
from .generate import surroundings
from .restore import contrast, symmetry, windows

DEST = OUT / "filter"


def sample(content, mode):
    im = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    h, w = im.shape[:2]
    s = min(h, w)
    x = (w - s) // 2
    y = (h - s) // 2
    true = cv2.resize(
        im[y : y + s, x : x + s], (256, 256), interpolation=cv2.INTER_AREA
    )
    if mode == 0 or mode == 1:
        return surface(true, [192, 256][mode]), true
    target = cv2.GaussianBlur(true, (0, 0), 13.0)
    field = cv2.resize(
        target.astype("f") * (31 / 255), (32, 32), interpolation=cv2.INTER_AREA
    )
    program = scene([surroundings([field], np.random.default_rng(152))], 256)
    return decode(program), target


def collect(row):
    i, uid = row
    cv2.setNumThreads(1)
    im, true = sample((CACHE / (uid + ".jpg")).read_bytes(), i % 3)
    bins = contrast(im)
    patches = windows(im)
    gram = np.zeros((3, 4, 26, 26), dtype="int64")
    for y, x in np.ndindex(4, 4):
        k, perm = symmetry(y, x)
        sl = np.s_[y::4, x::4]
        design = patches[sl].reshape(-1, 3, 25)[:, :, perm]
        error = (true[sl].astype("i2") - im[sl]).reshape(-1, 3)
        data = np.concatenate([design - design[:, :, [12]], error[:, :, None]], 2)
        for j in range(4):
            rows = data[bins[sl].ravel() == j].reshape(-1, 26).astype(float)
            gram[k, j] += (rows.T @ rows).round().astype("int64")
    return gram


if __name__ == "__main__":
    ids = sorted(
        targets()["train"],
        key=lambda uid: hashlib.sha256(("phase/" + uid).encode()).digest(),
    )[:120]
    with ProcessPoolExecutor(max_workers=3) as pool:
        gram = sum(pool.map(collect, enumerate(ids)))
    (DEST / "training.json").write_text(
        json.dumps({"ids": ids, "gram": gram.tolist()}, separators=(",", ":")) + "\n"
    )
