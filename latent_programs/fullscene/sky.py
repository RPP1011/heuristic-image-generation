"""Quilt two aligned pieces from three training backgrounds without fitting.

Only RGB5 means are softened near the cut. Each pattern/gain pair belongs
to a single donor at the exact same row and column. Corresponding coordinates
are a weak spatial prior, not a guarantee of matching perspective or depth.
"""

from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter

from codec import GAIN


def _seam(cost, target):
    """Minimum-cost boundary with one-cell steps and at least 1/4 per donor."""
    # Each entry is the number of cells taken from the first side.
    cuts = np.arange(16, 49)
    steps = 0.5 * (cost[:, cuts - 1] + cost[:, cuts])
    steps += ((cuts - target) / 14) ** 2
    back = np.zeros_like(steps, dtype=np.int8)
    for i in range(1, 64):
        pad = np.pad(steps[i - 1], 1, constant_values=np.inf)
        choices = np.stack([pad[:-2] + 0.24, pad[1:-1], pad[2:] + 0.24])
        back[i] = choices.argmin(axis=0) - 1
        steps[i] += choices.min(axis=0)
    j = steps[-1].argmin()
    value = steps[-1, j] / 64
    path = np.empty(64, dtype=np.intp)
    for i in reversed(range(64)):
        path[i] = cuts[j]
        j += back[i, j]
    return float(value), path


def _blend(a, b, mask):
    """Multiscale seam correction, with broader transitions at lower frequencies."""
    diff = a - b
    weight = mask.astype(np.float32)
    color = np.where(mask[..., None], a, b)
    for sigma in (0.65, 1.8, 4.5):
        smooth = gaussian_filter(weight, sigma, truncate=2.5)
        low = gaussian_filter(diff, (sigma, sigma, 0), truncate=2.5)
        color += (smooth - weight)[..., None] * low
        weight = smooth
    return np.rint(color).clip(0, 31).astype(np.uint8)


def synthesize(grids, seed):
    """Return a 64x64x5 grid and a JSON trace of the winning cut.

    For axis 0, source indices are top/bottom and path[x] is the first
    bottom row. For axis 1 they are left/right and path[y] the first right
    column. Source indices refer to the input sequence.
    """
    grids = np.asarray(grids)
    if grids.shape != (3, 64, 64, 5) or grids.dtype != np.uint8:
        raise ValueError("expected three 64x64x5 uint8 grids")
    if grids[..., :3].max() > 31 or grids[..., 4].max() >= len(GAIN):
        raise ValueError("invalid RGB5 or gain code")
    rng = np.random.default_rng(seed)
    rgb = grids[..., :3].astype(np.float32)
    strength = GAIN[grids[..., 4]] * (31 / 255)
    # Crossing a sharp contour is expensive even when the local colors match.
    texture = np.abs(rgb - gaussian_filter(rgb, (0, 1, 1, 0))).mean(-1) + strength
    layout = gaussian_filter(rgb, (0, 3, 3, 0))
    choices = []
    for a, b in combinations(range(3), 2):
        if np.array_equal(grids[a], grids[b]):
            continue
        diff = np.abs(rgb[a] - rgb[b]).mean(-1)
        cost = 0.55 * diff + 0.45 * gaussian_filter(diff, 1.5)
        cost += 0.45 * np.abs(texture[a] - texture[b]) + 0.18 * (
            texture[a] + texture[b]
        )
        disagreement = float(np.abs(layout[a] - layout[b]).mean())
        for axis in (0, 1):
            value, path = _seam(cost if axis else cost.T, rng.uniform(19, 45))
            # Perturb the ranking, giving a modest preference to stacking
            # above and below rather than cutting across a horizon.
            rank = (value + 0.2) * (1 + 0.12 * axis) * rng.uniform(0.88, 1.12)
            rank += 0.35 * disagreement
            choices.append((rank, value, a, b, axis, path))
    if choices:
        _, cost, a, b, axis, path = min(choices, key=lambda c: c[0])
    else:
        cost, a, b, axis, path = 0.0, 0, 1, 0, np.full(64, 32)
    if rng.integers(2):
        a, b = b, a
    mask = np.arange(64)[None, :] < path[:, None]
    if axis == 0:
        mask = mask.T
    out = np.where(mask[..., None], grids[a], grids[b])
    color = _blend(rgb[a], rgb[b], mask)
    changed = int(np.any(color != out[..., :3], axis=-1).sum())
    out[..., :3] = color
    return out, {
        "seed": int(seed),
        "sources": [a, b],
        "axis": axis,
        "path": path.tolist(),
        "cells": [int(mask.sum()), int((~mask).sum())],
        "color_adjusted": changed,
        "seam_cost": round(cost, 5),
    }
