"""Fit orientation tests to coarse judgments of foreground support, without COCO labels."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .generalize_study import image, splits
from .measure_outline import train
from .terrain_shape import HERE, features, grid, levels


def fit():
    marks = json.loads((HERE / "terrain_marks.json").read_bytes())
    groups, small = splits()
    pool = set(groups["development"] + groups["reserved"]) - set(small)
    if not set(map(int, marks)) <= pool:
        raise ValueError("Mark outside the fitting pool")
    frames = [cv.cvtColor(image(int(i), False), cv.COLOR_RGB2GRAY) for i in marks]
    fields = [grid(g) for g in frames]
    softened = [grid(cv.GaussianBlur(g, (3, 3), 0.65)) for g in frames]
    x = np.stack([features(q) for q in fields]).astype("f").astype(float)
    y = np.array([1 if v[0] in "gr" else -1 for v in marks.values()])
    kinds = np.array([1 if v[0] == "r" else -1 for v in marks.values()])
    edges = [
        (levels(q), int(v[1]))
        for q, v in zip(fields, marks.values(), strict=True)
        if v[0] in "gr"
    ]
    z = np.vstack([t[0] for t in edges]).astype("f").astype(float)
    labels = np.concatenate([np.where(np.arange(10) >= i, 1, -1) for _, i in edges])
    augmented = np.stack([features(q) for q in softened]).astype("f").astype(float)
    return {
        "gr": train(zip(np.vstack([x, augmented]), np.tile(y, 2), strict=True)),
        "r": train(zip(x[y > 0], kinds[y > 0], strict=True)),
        "boundary": train(zip(z, labels, strict=True)),
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(fit(), separators=(",", ":")) + "\n")
