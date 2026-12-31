"""Infer an object's support from a timed trace and RGB discontinuities."""

import json
from functools import lru_cache

import cv2
import numpy as np

from .stage import OUT


@lru_cache(maxsize=1)
def timing():
    fit = json.loads((OUT / "profile.json").read_text())
    w = np.array(fit["weights"], float)
    # A broad floor reflects the scene even when the cursor is elsewhere.
    # Use the excess above the outermost 600 ms on each side.
    return np.array(fit["lags"]), np.maximum(0.0, w - np.median(np.r_[w[:3], w[-3:]]))


def trace(event, mode):
    _, _, _, start, end, pts = event
    t0 = (start + end) / 2 + 2000 * (mode == "late")
    lag = pts[:, 0] - t0
    times, weights = timing()
    if mode == "uniform":
        relevance = (abs(lag) <= 650).astype(float)
    else:
        relevance = np.interp(lag, times, weights, left=0, right=0)
    if not relevance.any():
        relevance[abs(lag).argmin()] = 1
    # Each pointer-down gesture is treated as a connected stroke.
    mass = np.bincount(pts[:, 3].astype(int), weights=relevance)
    take = (pts[:, 3] == mass.argmax()) & (relevance > 0)
    p = pts[take, 1:3]
    w = relevance[take]
    return p, w / w.sum()


def path_shape(points, w, shape):
    h, b = shape
    xy = points * [b, h] - 0.5
    center = np.sum(xy * w[:, None], axis=0)
    radial = np.linalg.norm(xy - center, axis=1)
    # Suppress a fast sweep to a distant new subject.
    order = np.argsort(radial)
    cut = radial[order[np.searchsorted(w[order].cumsum(), 0.88)]]
    keep = radial <= max(cut * 1.1, 3)
    v = xy[keep]
    weights = w[keep] / w[keep].sum()
    center = np.sum(v * weights[:, None], 0)
    scale = np.sqrt(np.sum((v - center) ** 2 * weights[:, None], 0))
    axes = np.clip(2.1 * scale + 0.088 * min(h, b), 0.095 * min(h, b), 0.5 * min(h, b))
    delta = (np.indices(shape)[::-1].transpose(1, 2, 0) - center) / axes
    radial = np.linalg.norm(delta, axis=2)
    hull = np.zeros(shape, "uint8")
    cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(v).astype("i4")), 1)
    inside = np.maximum(
        np.clip(1.45 - radial, 0, 1), cv2.GaussianBlur(hull.astype("f"), (0, 0), 2.0)
    )
    return center, axes, radial, inside


def estimate(im, event, mode="fit"):
    pts, w = trace(event, mode)
    center, axes, r, prior = path_shape(pts, w, im.shape[:2])
    if mode == "path":
        return prior
    return partition(im, center, axes, r, prior)


def partition(im, center, axes, r, prior):
    # A hard inner seed, weak path support, a distant border, and no labels.
    mask = np.where((r < 1.2) | (prior > 0.27), cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(
        "uint8"
    )
    mask[r > 2.4] = cv2.GC_BGD
    mask[[0, -1]] = mask[:, [0, -1]] = cv2.GC_BGD
    mask[r < 0.18] = cv2.GC_FGD
    c = np.minimum(
        np.maximum(center.round().astype(int), 0), np.array(mask.shape[::-1]) - 1
    )
    mask[c[1], c[0]] = cv2.GC_FGD
    cv2.setRNGSeed(3849)
    if (mask == cv2.GC_BGD).sum() < 5 or (mask & 1).sum() < 5:
        return prior
    bg, fg = np.zeros((2, 1, 65), float)
    cv2.grabCut(im, mask, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask & 1)
    k = labels[c[1], c[0]]
    if not k or stats[k, 4] < max(9, 0.28 * np.prod(axes)):
        return prior
    region = (labels == k).astype("f")
    return cv2.GaussianBlur(region, (0, 0), 0.7)


def preview(im):
    h, w = im.shape[:2]
    scale = 128 / max(h, w)
    return cv2.resize(
        im,
        (max(8, round(w * scale)), max(8, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
