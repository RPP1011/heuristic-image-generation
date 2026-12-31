"""Fit or assess only from predicted support and real RGB, with no annotation path."""

import json
from collections import defaultdict

import cv2
import numpy as np

from discovery.lighting import profile
from quality.data import CACHE as PHOTOS
from quality.data import targets

from .data import CACHE, OUT

ROOT = OUT / "light"


def moments(image, mask):
    # Fit a log brightness difference at each ground point relative to
    # other pixels at the same height in the image.
    y, x = np.where(mask)
    if not len(x):
        return
    t, b, l, r = y.min(), y.max() + 1, x.min(), x.max() + 1
    h, w = mask.shape
    width = r - l
    d = np.sqrt(width * (b - t))
    if d < 3 or b >= h:
        return
    dx = (np.arange(w) + 0.5 - (l + r) / 2) / width
    dy = (np.arange(h) + 0.5 - b) / d
    flank = (abs(dx) >= 0.80) & (abs(dx) < 1.22)
    columns = abs(dx) < 0.65
    rows = (dy >= 0) & (dy < 0.31)
    if flank.sum() < 2 or rows.sum() < 1 or columns.sum() < 2:
        return
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    light = np.log(12 + small[rows].astype(float) @ [0.25, 0.5, 0.25])
    near, wide = profile(dx[None, :], dy[rows, None])

    def contrast(v):
        return (v[:, columns] - v[:, flank].mean(1, keepdims=True)).ravel()

    target = contrast(light).clip(-0.95, 0.95)
    z = np.stack([contrast(near), contrast(wide), np.ones_like(target), target])
    return z @ z.T / len(target)


def train():
    allowed = set(targets()["train"])
    samples = defaultdict(list)
    for p in sorted((CACHE / "support").glob("*.npy")):
        uid = p.stem.split("-")[0]
        if uid not in allowed:
            continue
        m = cv2.resize(np.load(p), (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
        samples[uid].append(m)
    return PHOTOS, samples


def test():
    data = defaultdict(list)
    with np.load(OUT / "proposals.npz") as cases:
        assert cases["methods"][-1] == "learned"
        for uid, m in zip(
            cases["ids"], np.unpackbits(cases["fields"][:, -1], axis=2), strict=True
        ):
            data[str(uid)].append(m)
    return CACHE, data


def collect(phase):
    folder, items = train() if phase == "fit" else test()
    summaries = []
    coverage = {}
    for uid, masks in sorted(items.items()):
        image = cv2.imread(str(folder / (uid + ".jpg")))[:, :, ::-1].copy()
        matrices = [v for m in masks if (v := moments(image, m)) is not None]
        coverage[uid] = [len(masks), len(matrices)]
        if matrices:
            summaries.append(np.mean(matrices, axis=0))
    (ROOT / (phase + "-counts.json")).write_text(json.dumps(coverage, indent=1) + "\n")
    print(phase, len(coverage), len(summaries), np.sum(list(coverage.values()), axis=0))
    return np.stack(summaries)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    matrix = collect("fit").mean(0)
    (ROOT / "moments.json").write_text(
        json.dumps(matrix.round(10).tolist(), separators=(",", ":")) + "\n"
    )
