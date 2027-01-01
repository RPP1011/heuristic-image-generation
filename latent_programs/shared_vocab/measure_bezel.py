"""Fit display checks to direct RGB judgments, excluding the 35 original photos."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from .bezel_shape import context, describe
from .generalize_study import image, splits
from .measure_outline import train
from .notebook_shape import _screens
from .profile_shape import HERE


def classify(q, marks):
    """Match a fitting contour to a newly marked panel, never to a whole laptop."""
    good = []
    for role, view, l, t, r, b in marks:
        if role in ("tv", "lid"):
            m, n = q.min(0)
            u, j = q.max(0)
            a = max(min(u, r) - max(m, l), 0) * max(min(j, b) - max(n, t), 0)
            iou = a / ((r - l) * (b - t) + (u - m) * (j - n) - a)
            if iou > 0.45:
                good.append((iou, role))
    return max(good)[1] if good else "-"


def sample(uid):
    g = cv.cvtColor(image(uid, False), cv.COLOR_RGB2GRAY)
    return uid, context(g), [(q, describe(g, q)) for q in _screens(g, broad=True)]


def fit(samples, marks):
    labels = []
    local = []
    global_examples = []
    for i, h, rows in samples:
        objects = marks.get(i, [])
        desk = any(t[0] in ("tv", "lid", "keyboard", "laptop") for t in objects)
        global_examples.append((h, 1 if desk else -1))
        for q, x in rows:
            labels.append(classify(q, objects))
            local.append(x)
    x = np.stack(local)
    y = np.array(labels)
    model = {}
    for k in ["panel", "lid", "tv"]:
        take = y != "-" if k == "lid" else np.ones(len(y), bool)
        positive = y != "-" if k == "panel" else y == k
        model[k] = train(zip(x[take], np.where(positive[take], 1, -1), strict=True))
    model["desk"] = train(global_examples)
    return model


def build(workers):
    marks = {
        int(k): v
        for k, v in json.loads((HERE / "anchor_marks.json").read_bytes()).items()
    }
    groups, small = splits()
    pool = set(groups["development"] + groups["reserved"]) - set(small)
    if not set(marks) <= pool:
        raise ValueError("Mark outside the fitting set")
    with Pool(workers) as group:
        return fit(group.imap(sample, sorted(pool), chunksize=10), marks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    cv.setNumThreads(1)
    args.output.write_text(
        json.dumps(build(args.workers), separators=(",", ":")) + "\n"
    )
