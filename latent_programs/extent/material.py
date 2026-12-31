"""Screened Poisson fit using color, edge agreement and validity across views."""

from functools import lru_cache

import cv2
import numpy as np

from contours.fit import MASS, average
from quality.fit import blur


@lru_cache(maxsize=4)
def spectrum(h, w):
    # Eigenvalues of forward differences with a free outer boundary.
    return (
        4 * np.sin(np.pi * np.arange(h)[:, None] / (2 * h)) ** 2
        + 4 * np.sin(np.pi * np.arange(w)[None, :] / (2 * w)) ** 2
    ).astype("f")


def integrate(color, gradients, screen=0.028):
    # Minimize screen*||u-color||^2 + sum_axis ||D u-gradient||^2.
    rhs = screen * color
    for k, g in enumerate(gradients):
        b = np.swapaxes(rhs, k, 0)
        v = np.swapaxes(g, k, 0)
        b[1:] += v
        b[:-1] -= v
    denom = spectrum(*color.shape[:2]) + screen
    return np.stack(
        [cv2.idct(cv2.dct(c.copy()) / denom) for c in rhs.transpose(2, 0, 1)], axis=2
    )


def reliability(views, signed, ids):
    # Estimate the credibility of each observation at the scale of a bound region.
    grid = ids.repeat(4, 0).repeat(4, 1)
    counts = np.bincount(grid.ravel())
    coarse = np.stack([blur(v, 2.0) for v in views])
    residual = np.mean((coarse - average(coarse)) ** 2, axis=-1)
    valid = (0.12 + 0.88 * np.clip(0.5 + signed / 7, 0, 1)) / np.sqrt(
        1 + residual / 1600
    )
    trust = np.stack(
        [np.bincount(grid.ravel(), v.ravel()) / np.maximum(1, counts) for v in valid]
    )
    trust *= MASS[:, None]
    shares = 0.36 * MASS[:, None] + 0.64 * trust / np.maximum(1e-8, trust.sum(0))
    weight = np.stack([blur(w[grid].astype("f"), 1.9) for w in shares])
    return weight, shares[:, 1:]


def derivatives(views, weight, axis):
    # Score complete RGB derivatives jointly. Opposing derivatives must not
    # become a spurious achromatic or colored contour by channel selection.
    diff = np.diff(views, axis=axis + 1)
    v = weight.swapaxes(1, axis + 1)
    prior = ((v[:, 1:] + v[:, :-1]) * 0.5).swapaxes(1, axis + 1)[..., None]
    mean = np.sum(prior * diff, axis=0)
    err = np.mean((diff - mean) ** 2, axis=-1, keepdims=True)
    tension = np.mean(mean**2, axis=-1, keepdims=True)
    agreement = 1 / np.sqrt(1 + err / (64 + 0.85 * tension))
    a = prior * (0.16 + 0.84 * agreement)
    g = (a * diff).sum(0) / a.sum(0)
    # Restore small losses of contrast where directions agree, damp isolated noise.
    coherent = tension / (
        25 + np.sum(prior * np.mean(diff**2, axis=-1, keepdims=True), axis=0)
    )
    return g * (0.84 + 0.34 * coherent)


def surface(views, signed, ids):
    w, shares = reliability(views, signed, ids)
    color = (views * w[..., None]).sum(0)
    grad = [derivatives(views, w, k) for k in (0, 1)]
    result = integrate(color, grad)
    return result.clip(0, 255).astype("f"), shares
