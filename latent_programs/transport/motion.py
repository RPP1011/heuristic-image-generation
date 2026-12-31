"""Freeze whole-frame partitions without touching the following frame."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from affinity.fit import regions
from contours.fit import XY, register
from quality.fit import SIDE, N

from .data import ROOT
from .register import bind, match, warp

METHODS = ["previous", "alignment", "grid", "shifted", "full"]
STEP = SIDE // N
CELLS = np.indices((N, N))[::-1].transpose(1, 2, 0).copy()
CENTERS = ((CELLS + 0.5) * STEP - 0.5).astype("f")


def split():
    return json.loads(Path("run/affinity/split.json").read_bytes())["clips"]["test"]


def sample(path):
    frame = np.load(path)
    assert frame.shape == (128, 128, 3)
    return SimpleNamespace(
        rgb=cv2.resize(frame.astype("f"), (SIDE, SIDE)),
        sdf=np.full((SIDE, SIDE), 9, "f"),
        context=np.zeros_like(frame),
    ), False


def in_source(labels, offset):
    # Bring the fitted partition back to reference cells. Invert the small
    # drift from the mean pose by fixed point iteration with border extension.
    sites = CENTERS
    for _ in range(5):
        sites = CENTERS - warp(offset, sites)
    x, y = np.clip(np.floor((sites + 0.5) / STEP).astype(int), 0, N - 1).transpose(
        2, 0, 1
    )
    return labels[y, x]


def partition(paths):
    cv2.setNumThreads(1)
    group = [sample(p) for p in reversed(paths)]
    alpha = np.ones((SIDE, SIDE), "f")
    (previous, _, _), maps = register(group, return_maps=True)
    old = in_source(regions(previous, alpha), maps[0] - XY)
    (views, _, _), moves, confidence = match(group)
    aligned = in_source(regions(views, alpha), moves[0])
    shifted = [
        np.roll(x, (SIDE // 2, SIDE // 2), axis=(1, 2)) for x in (moves, confidence)
    ]
    wrong = in_source(bind(views, alpha, *shifted), moves[0])
    full = in_source(bind(views, alpha, moves, confidence), moves[0])
    g = round(np.sqrt(len(np.unique(full))))
    x, y = (CELLS * g // N).transpose(2, 0, 1)
    grid = y * g + x + 1
    return np.stack([old, aligned, grid, wrong, full]).astype("uint16")


def run():
    items = [
        (key, i, paths[i - 2 : i + 1])
        for key, paths in sorted(split().items())
        for i in range(2, len(paths) - 1, 3)
    ]
    assert len(items) == 96
    with ProcessPoolExecutor(max_workers=2) as pool:
        values = np.stack(list(pool.map(partition, [row[-1] for row in items])))
    counts = np.array([[len(np.unique(x)) for x in row] for row in values])
    assert values.min() > 0
    np.savez_compressed(
        ROOT / "regions.npz",
        methods=METHODS,
        clip=[k for k, _, _ in items],
        frame=[i for _, i, _ in items],
        regions=values,
        counts=counts,
    )
    print(len(values), counts.mean(0))


if __name__ == "__main__":
    run()
