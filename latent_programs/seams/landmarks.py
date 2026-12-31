"""Multiscale local correspondence. Inputs are two luminance images and two grids."""

import json
from functools import lru_cache

import cv2
import numpy as np

from .generate import ROOT as BASE

ROOT = BASE / "landmarks"
SCALES = (1, 2, 4)
COLUMNS = [
    f"{name}_{r}"
    for r in SCALES
    for name in ("normalized", "signed_gradient", "axis", "contrast")
]
OFFSETS = np.mgrid[-10:11:2, -10:11:2][::-1].reshape(2, -1).T.copy()
# Prefer the closest offset, then row-major order, in an exact tie.
OFFSETS = OFFSETS[np.argsort((OFFSETS**2).sum(1), kind="stable")]
NCC = COLUMNS.index("normalized_2")
METHODS = ["initial", "ncc", "equal", "learned"]


def light(im):
    return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f")


def maps(im):
    for r in SCALES:
        y = cv2.GaussianBlur(im, (0, 0), 0.63 * r)
        dy, dx = np.gradient(y)
        mag = np.sqrt(dx * dx + dy * dy + 1)
        # Last two doubled-angle channels ignore contrast reversal.
        field = np.stack(
            [y, dx, dy, (dx * dx - dy * dy) / mag, 2 * dx * dy / mag, mag], axis=-1
        )
        yield cv2.copyMakeBorder(
            field, 2 * r, 2 * r, 2 * r, 2 * r, cv2.BORDER_REFLECT_101
        )


def patches(field, xy, r):
    y, x = xy.T[::-1]
    shifts = np.arange(5) * r
    a = field[
        y[:, None, None] + shifts[None, :, None],
        x[:, None, None] + shifts[None, None, :],
    ]
    center = a[:, :, :, 0].mean((1, 2))
    a[:, :, :, 0] -= center[:, None, None]
    for f in [a[..., 0:1], a[..., 1:3], a[..., 3:5], a[..., 5:]]:
        v = f.reshape(len(xy), -1)
        v /= np.sqrt(np.square(v).sum(1, keepdims=True) + 16)
        yield v


def similarity(left, right, xy, targets):
    # xy is N x 2, targets N x K x 2. Gather each target descriptor once.
    _h, w = right.shape
    coords = targets[..., 0] + w * targets[..., 1]
    idx, inv = np.unique(coords, return_inverse=True)
    q = np.column_stack([idx % w, idx // w])
    cols = []
    for r, a, b in zip(SCALES, maps(left), maps(right), strict=True):
        for src, dst in zip(patches(a, xy, r), patches(b, q, r), strict=True):
            # Limit temporaries for a large site set.
            cols.append(np.einsum("ic,ijc->ij", src, dst[inv.reshape(coords.shape)]))
    return np.stack(cols, -1)


@lru_cache(maxsize=1)
def weights():
    d = json.loads((ROOT / "weights.json").read_text())["full"]
    return np.array(d["weights"], "f") / 4096


def locate(left, right, xy, guess, controls=False):
    targets = guess[:, None, :] + OFFSETS[None, :, :]
    valid = ((targets >= 0) & (targets < right.shape[::-1])).all(2)
    targets = np.clip(targets, 0, np.array(right.shape[::-1]) - 1)
    x = similarity(left, right, xy, targets)

    def choose(score):
        i = np.where(valid, score, -np.inf).argmax(1)
        return targets[np.arange(len(i)), i]

    learned = choose(x @ weights())
    if controls:
        return np.stack([guess, choose(x[..., NCC]), choose(x.mean(2)), learned])
    return learned
