"""Describe the support for an upright outline at each competing site."""

import cv2 as cv
import numpy as np


def describe(image, shape, windows):
    """Keep pooled directional counts in body coordinates, dropping the pixels."""
    windows = np.asarray(windows)
    weight, x, t, h = windows.T
    # Reject duplicate support from nearly co-located windows in neighboring scales.
    dx = (x[:, None] - x) / h[:, None]
    dy = (t[:, None] - t) / h[:, None]
    scale = np.log(h[:, None] / h)
    far = np.abs(dx) > 0.28
    mismatch = np.hypot(dy, 0.45 * scale) + 0.055 * abs(dx)
    other = np.where(far, weight - 2 * mismatch, -2).max(1)
    above = np.where((abs(dx) < 0.12) & (dy > 0.23), weight, -2).max(1)
    metrics = [weight, other, above]
    names = ["upright", "nearby", "stacked"]
    # The central 24 samples cover the height. Four columns cover the trunk.
    u = (np.arange(24) - 11.5) / 24
    v = (np.arange(32) - 3.5) / 24
    sy, sx = np.array(image.shape[:2]) / shape
    xx, yy = np.broadcast_arrays(
        (x[:, None, None] + h[:, None, None] * u) * sx - 0.5,
        (t[:, None, None] + h[:, None, None] * v[:, None]) * sy - 0.5,
    )
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    a = cv.remap(
        gray,
        xx.astype("f").reshape(-1, 24),
        yy.astype("f").reshape(-1, 24),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    a = a.reshape(-1, 32, 24).astype("f")
    gx = a[:, :, 2:] - a[:, :, :-2]
    gx = np.pad(gx, ((0, 0), (0, 0), (1, 1)), mode="edge")
    gy = np.pad(a[:, 2:] - a[:, :-2], ((0, 0), (1, 1), (0, 0)), mode="edge")
    mag = abs(gx) + abs(gy)
    for name, value in [
        ("strength", mag),
        ("upright", abs(gx) - abs(gy)),
        ("slope", abs(gx + gy) - abs(gx - gy)),
    ]:
        region = value.reshape(-1, 8, 4, 6, 4).mean((2, 4))
        side = region[:, :, :3]
        other = region[:, :, 3:][:, :, ::-1]
        norm = mag.mean((1, 2))[:, None, None] + 6
        sums = (side + (-1 if name == "slope" else 1) * other) / norm
        for j in range(8):
            for k, part in enumerate(["outside", "flank", "center"]):
                metrics.append(sums[:, j, k])
                names.append(f"band{j}_{part}_{name}")
    for j in range(8):
        band = a[:, 4 * j : 4 * j + 4]
        center = band[:, :, 10:14].mean((1, 2))
        outer = band[:, :, [4, 5, 18, 19]].mean((1, 2))
        metrics.append(abs(center - outer) / (band.std((1, 2)) + 4))
        names.append(f"band{j}_contrast")
    return names, np.column_stack(metrics).astype("f")


def evaluate(values, rules):
    """Accumulate exported tree votes without requiring the training toolkit."""
    result = np.full(len(values), rules["base"], dtype=float)

    def add(node, sites):
        if not len(sites):
            return
        if isinstance(node, list):
            field, cut, left, right = node
            small = values[sites, field] <= cut
            add(left, sites[small])
            add(right, sites[~small])
        else:
            result[sites] += node

    for tree in rules["trees"]:
        add(tree, np.arange(len(values)))
    return result
