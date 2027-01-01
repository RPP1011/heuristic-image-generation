"""Fit short structural checks for scene layout and individual room surfaces."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from . import plane_shape as ps
from .measure_near import rules
from .measure_outline import train


def coverage(regions):
    """Fraction of a grid cell covered by an independently drawn fitting polygon."""
    n = ps.SIDE
    images = np.zeros((3, n * 10, n * 10), "u1")
    for name, *coords in regions:
        if len(coords) == 4:
            x, y, r, b = coords
            coords = [x, y, r, y, r, b, x, b]
        q = np.asarray(coords, dtype=float).reshape(-1, 2)
        if not (3 <= len(q) <= 12 and np.all((q >= 0) & (q <= 10))):
            raise ValueError(regions)
        cv.fillPoly(
            images["wfc".index(name)],
            [np.rint((q * n - 0.5) * 16).astype("i")],
            1,
            shift=4,
        )
    return images.reshape(3, n, 10, n, 10).mean((2, 4)).reshape(3, -1).T


def sample(task):
    uid, g, regions = task
    counts = coverage(regions)
    return uid, ps.features(g), counts


def local_fit(task):
    role, features, labels, marked = task
    rng = np.random.default_rng(133)
    selected = []
    for j, (rows, y, known) in enumerate(zip(features, labels, marked, strict=True)):
        pos = np.flatnonzero(y >= 0.57)
        neg = np.flatnonzero(y < 0.12)
        take = min(50 if known else 6, len(neg))
        for n in rng.choice(neg, take, replace=False):
            selected.append((rows[n], -1, 1.0))
        for n in pos:
            selected.append((rows[n], 1, 2.0))
    return role, rules(selected)


def scene_fit(task):
    name, ctx, y = task
    return name, train(zip(ctx, np.where(y, 1, -1), strict=True))


def fit_scene(pool, contexts, marks):
    order = sorted(contexts)
    x = np.stack([contexts[i] for i in order]).astype("f").astype(float)
    present = np.asarray(
        [[any(r[0] == k for r in marks.get(i, [])) for k in "wfc"] for i in order]
    )
    jobs = [("room", x, present.any(1))]
    for j, k in enumerate("wfc"):
        if present[:, j].sum() >= 12:
            jobs.append((k, x, present[:, j]))
    return dict(pool.map(scene_fit, jobs))


def fit_regions(pool, images, marks):
    rows = list(
        pool.imap(
            sample,
            ((i, images[i], marks.get(i, [])) for i in sorted(images)),
            chunksize=8,
        )
    )
    ids, x, t = zip(*rows, strict=True)
    marked = [i in marks for i in ids]
    tasks = [
        (name, x, [y[:, j] for y in t], marked)
        for j, name in enumerate("wfc")
        if sum(np.any(y[:, j] > 0.5) for y in t) >= 12
    ]
    return dict(pool.map(local_fit, tasks))


def rebuild(pool):
    from .generalize_study import image, splits

    groups, small = splits()
    order = sorted(set(groups["development"] + groups["reserved"]) - small)
    labels = json.loads((ps.HERE / "plane_marks.json").read_bytes())
    marks = {int(i): v for i, v in labels.items()}
    if set(marks) - set(order):
        raise ValueError("unexpected fitting mark")
    images = {i: cv.cvtColor(image(i, False), cv.COLOR_RGB2GRAY) for i in order}
    ctx = dict(
        zip(order, pool.imap(ps.room, images.values(), chunksize=10), strict=True)
    )
    return {
        "scene": fit_scene(pool, ctx, marks),
        "regions": fit_regions(pool, images, marks),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    cv.setNumThreads(1)
    with Pool(args.workers) as pool:
        votes = rebuild(pool)
    args.output.write_text(json.dumps(votes, separators=(",", ":")) + "\n")
