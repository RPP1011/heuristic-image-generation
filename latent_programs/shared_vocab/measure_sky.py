"""Fit auditable threshold votes on coarse top-down development marks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .generalize_study import image
from .sky_cells import HERE, features


def examples():
    marks = json.loads((HERE / "sky_marks.json").read_bytes())
    for uid, depth in marks.items():
        g = cv.cvtColor(image(int(uid), False), cv.COLOR_RGB2GRAY)
        target = np.arange(10)[:, None] < [int(x, 16) for x in depth]
        yield int(uid), features(g), target


def learn(cases, steps=100):
    keys = list(cases[0][1])
    y = np.stack([c[2] for c in cases]).ravel()
    x = (
        np.stack([np.stack(list(c[1].values())) for c in cases])
        .transpose(1, 0, 2, 3)
        .reshape(len(keys), -1)
    )
    # Joint histogram for every feature and possible integer split.
    bins = (
        x.astype(np.int32) + 127 + np.arange(len(keys), dtype=np.int32)[:, None] * 256
    ).ravel()
    w = np.where(y, 0.5 / y.sum(), -0.5 / (~y).sum())
    units = 4096
    selected = []
    for _ in range(steps):
        hist = np.bincount(
            bins, weights=np.tile(w, len(keys)), minlength=len(keys) * 256
        ).reshape(-1, 256)
        edge = w.sum() - 2 * hist.cumsum(1)
        i, j = np.unravel_index(abs(edge).argmax(), edge.shape)
        vote = round(float(np.arctanh(np.clip(edge[i, j], -0.95, 0.95))) * units)
        threshold = int(j) - 127
        selected.append([keys[i], threshold, vote])
        w *= np.exp(-np.sign(w) * np.where(x[i] > threshold, vote, -vote) / units)
        w /= abs(w).sum()
    return {"units": units, "tests": selected}


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(learn(list(examples())), indent=1) + "\n")
