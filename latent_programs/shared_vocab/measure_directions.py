"""Rebuild directional vote tables using only RGB and manual head landmarks.

An entry in marked_crowns gives x, y and diameter in unpadded pixels.
Images with no marks still contribute to the distribution of natural edges.
No COCO category or segmentation file is opened.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from vocab_evidence.features import unpad

from .directional import GRID, TABLE, directions, peaks
from .observe import read_image


def sample(g, x, y, d):
    # 16 pixels per diameter. The grid includes the upper torso.
    t = np.arange(-8, GRID * 4 + 8)
    xx, yy = np.meshgrid(x + (t - 22) * d / 16, y + (t - 14) * d / 16)
    img = cv.remap(
        g,
        xx.astype("f"),
        yy.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT_101,
    )
    return directions(img, 4)[2:-2, 2:-2]


def mirrored(patches):
    grid = np.stack(patches)
    other = grid[:, :, ::-1, :][:, :, :, [0, 5, 4, 3, 2, 1]]
    return np.concatenate([grid, other]).reshape(len(grid) * 2, -1)


def difference(positives, negatives, reg, *, include_positive=False):
    """Correct for correlated edges, e.g. a vertical line spanning many cells."""
    cov = np.cov(negatives, rowvar=False)
    if include_positive:
        cov += np.cov(positives, rowvar=False)
    diff = positives.mean(0) - negatives.mean(0)
    weights = np.linalg.solve(cov + np.eye(len(cov)) * reg, diff)
    return (weights / np.linalg.norm(weights)).reshape(GRID, GRID, 6).astype("f")


def measure(frames, *, minimum=1.04, support=None):
    near, center, background = [], [], []
    for g, marks in frames:
        for x, y, d in marks:
            center.append(sample(g, x, y, d))
            near.extend(sample(g, x, y, d * size) for size in [0.93, 1, 1.07])
        for k in [1.3, 0.8]:
            small = cv.resize(
                g,
                None,
                fx=k,
                fy=k,
                interpolation=cv.INTER_LINEAR if k > 1 else cv.INTER_AREA,
            )
            cells = directions(small, 4)
            if min(cells.shape[:2]) < GRID:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(
                cells, (GRID, GRID), axis=(0, 1)
            )
            background.append(
                windows[::4, ::4].transpose(0, 1, 3, 4, 2).reshape(-1, GRID * GRID * 6)
            )
    repeat = difference(mirrored(near), np.concatenate(background), 0.009)
    if support is not None:
        repeat *= support
        repeat /= np.linalg.norm(repeat)
    hits, others = [], []
    for g, marks in frames:
        for _, a, b, size, field in peaks(g, repeat, minimum=minimum):
            same = any(
                np.hypot(a - x, b - y) < 0.36 * size and 0.55 < d / size < 1.75
                for x, y, d in marks
            )
            (hits if same else others).append(field)
    contrast = difference(
        mirrored(hits + center), mirrored(others), 0.15, include_positive=True
    )
    if support is not None:
        contrast *= support
        contrast /= np.linalg.norm(contrast)
    return repeat, contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    samples = json.loads(TABLE.with_name("marked_crowns.json").read_bytes())
    frames = []
    for uid, marks in samples.items():
        rgb = unpad(
            read_image(TABLE.parents[2] / f"cache/inverse_frames/{uid}-frame.rgb.png")
        )
        frames.append((cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), marks))
    repeat, contrast = measure(frames)
    rules = {"units": 512, "angles": [0, 30, 60, 90, 120, 150]}
    for name, weights in [("repeat", repeat), ("contrast", contrast)]:
        rules[name] = np.rint(weights * 512).astype(int).tolist()
    args.output.write_text(json.dumps(rules, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
