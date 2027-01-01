"""Pool recurring groups of short edge fragments at three different scales."""

import cv2 as cv
import numpy as np

from .profile_shape import field


def blocks(g):
    """Four rows and columns of local edge orientation votes around each point."""
    out = []
    for sz in (136, 86, 54):
        s = sz / max(g.shape)
        q = field(cv.resize(g, None, fx=s, fy=s, interpolation=cv.INTER_AREA))
        if min(q.shape[:2]) < 4:
            continue
        r = np.lib.stride_tricks.sliding_window_view(q, (4, 4), axis=(0, 1))[::2, ::2]
        n, m = r.shape[:2]
        p = np.ascontiguousarray(r.transpose(0, 1, 3, 4, 2)).reshape(n * m, -1)
        p[:, 6::8] *= 0.5
        p[:, 7::8] *= 0.5
        p /= np.sqrt((p * p).sum(1, keepdims=True) + 0.35)
        a = np.repeat((np.arange(n) + 0.5) / n, m)
        b = np.tile((np.arange(m) + 0.5) / m, n)
        out.append((p, a, b))
    return out


def pool(g, centers):
    """Count recurring motifs and record typical deviations from each center."""
    z = blocks(g)
    x, y, h = [np.concatenate(v) for v in zip(*z, strict=True)]
    k = len(centers)
    scores = x @ centers.T - 0.5 * (centers**2).sum(1)
    idx = scores.argmax(1)
    weights = np.zeros_like(scores)
    weights[np.arange(len(x)), idx] = 1
    residual = x - centers[idx]
    bands = np.stack(
        [np.ones(len(y)), 1.5 * (y - 0.5), abs(h - 0.5) * 3 - 0.75], 1
    ).astype("f")
    features = []
    for col in bands.T:
        v = (weights * col[:, None]).T @ residual
        features.append(v.ravel())
    a = np.stack(features)
    a = np.sign(a) * np.sqrt(abs(a))
    a /= np.sqrt((a * a).sum(axis=1, keepdims=True) + 1e-5)
    xhist = []
    for m in [1, 2, 3]:
        span = m * m
        group = (np.floor(y * m) * m + np.floor(h * m)).astype(int)
        bins = np.bincount(group * k + idx, minlength=span * k).reshape(-1, k)
        u = np.sqrt(bins / (bins.sum(1, keepdims=True) + 1e-5))
        xhist.append(u.ravel() / m)
    return a, np.concatenate(xhist)


def descriptor(g, centers):
    """Pool motif counts and signed changes across height and distance to the side."""
    v, b = pool(g, centers)
    return np.concatenate([v[0], 0.6 * v[1], 0.25 * v[2], b])


def judge(g, centers, linear):
    return float(descriptor(g, centers) @ linear[0] + linear[1])
