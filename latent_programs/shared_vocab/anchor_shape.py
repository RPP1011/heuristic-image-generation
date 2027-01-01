"""Locate recurring arrangements of edges at different positions and scales."""

import cv2 as cv
import numpy as np

from .profile_shape import field

STEPS = 7
SIDE = 9
SCALES = (15, 18, 22, 27, 33, 40, 49, 60, 73, 89, 109, 133, 158)


def windows(g):
    """Return the cell matrix and mapping from lattice to input pixel centers."""
    for d in SCALES:
        if d > max(g.shape) * 1.1:
            break
        k = 2 * STEPS / d
        if min(g.shape) * k < 6:
            continue
        small = cv.resize(
            g,
            None,
            fx=k,
            fy=k,
            interpolation=cv.INTER_AREA if k < 1 else cv.INTER_LINEAR,
        )
        a = field(small)
        pad = SIDE // 2
        # Eliminate mostly clipped windows before forming the large design matrix.
        x0, y0 = 2, 1
        h, w = a.shape[0] - 2 * y0, a.shape[1] - 2 * x0
        if min(h, w) <= 0:
            continue
        q = cv.copyMakeBorder(
            a, pad - y0, pad - y0, pad - x0, pad - x0, cv.BORDER_CONSTANT
        )
        z = np.lib.stride_tricks.sliding_window_view(q, (SIDE, SIDE), axis=(0, 1))
        x = (np.arange(w) + x0 + 0.25) * d / STEPS - 0.5
        y = (np.arange(h) + y0 + 0.25) * d / STEPS - 0.5
        yield z.transpose(0, 1, 3, 4, 2), d, x, y


def scan(g, weights, minimum, *, patches=False, limit=2):
    """Return per-rule peaks, suppressing neighboring positions across scales."""
    found = [[] for _ in weights]
    for a, d, x, y in windows(g):
        h, w = a.shape[:2]
        s = (a.reshape(h * w, -1) @ weights.T).reshape(h, w, -1)
        peaks = cv.dilate(s, np.ones((5, 5), "u1")).reshape(s.shape)
        yy, xx, kk = np.where((s >= minimum) & (s == peaks))
        for j, i, k in zip(yy, xx, kk, strict=True):
            found[k].append(
                (
                    float(s[j, i, k]),
                    float(x[i]),
                    float(y[j]),
                    d,
                    a[j, i].copy() if patches else None,
                )
            )
    out = []
    for choices in found:
        keep = []
        for q in sorted(choices, key=lambda a: -a[0]):
            if all(
                abs(q[1] - u) > 0.44 * max(d, q[3])
                or abs(q[2] - v) > 0.36 * max(d, q[3])
                for _, u, v, d, _ in keep
            ):
                keep.append(q)
                if len(keep) >= limit:
                    break
        out.append(keep)
    return out
