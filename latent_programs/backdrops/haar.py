"""One-level conditional Haar synthesis with a shared directional model."""

import json
from functools import lru_cache

import cv2
import numpy as np

from .data import ROOT

LEVELS = (32, 64, 128)
BINS = np.float32([2, 6, 14, 30, 55])
FLIP = [0, 3, 5, 1, 6, 2, 4, 7]
DIM = 16


def split(image):
    a, b, c, d = image[::2, ::2], image[::2, 1::2], image[1::2, ::2], image[1::2, 1::2]
    coarse = (a + b + c + d) * 0.25
    return coarse, np.stack(
        [b + d - a - c, c + d - a - b, a + d - b - c], axis=2
    ) * 0.25


def merge(coarse, detail):
    x, y, c = (detail[:, :, i] for i in range(3))
    n = coarse.shape[0]
    image = np.empty((2 * n, 2 * n, *coarse.shape[2:]), "f")
    image[::2, ::2] = coarse - x - y + c
    image[::2, 1::2] = coarse + x - y - c
    image[1::2, ::2] = coarse - x + y - c
    image[1::2, 1::2] = coarse + x + y + c
    return image


def neighborhood(coarse, step=1, offset=(0, 0)):
    padded = cv2.copyMakeBorder(coarse, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    n = coarse.shape[0]
    oy, ox = offset
    subset = np.s_[oy::step, ox::step]
    return np.stack(
        [
            padded[y : y + n, x : x + n][subset] - coarse[subset]
            for y, x in np.ndindex(3, 3)
            if (y, x) != (1, 1)
        ],
        axis=2,
    )


def features(delta):
    # Put the dominant axis first. The orientation and contrast class
    # are completely determined by the coarse input.
    gray = (
        delta
        if delta.ndim == 3
        else cv2.transform(
            delta.reshape(-1, 8, 3), np.float32([[0.299, 0.587, 0.114]])
        ).reshape(delta.shape[:3])
    )
    rms = np.sqrt((gray**2).mean(2))
    vertical = abs(gray[:, :, 6] - gray[:, :, 1]) > abs(gray[:, :, 4] - gray[:, :, 3])
    code = np.searchsorted(BINS, rms)
    d = delta.copy()
    d[vertical] = delta[vertical][:, FLIP]
    ordered = gray.copy()
    ordered[vertical] = gray[vertical][:, FLIP]
    ratio = ordered / (3 + rms[..., None])
    weight = 1 / (1 + ratio * ratio)
    if d.ndim == 4:
        weight = weight[..., None]
    return np.concatenate([d, d * weight], axis=2), code, vertical


def orient(detail, vertical):
    out = detail.copy()
    out[vertical] = detail[vertical][:, [1, 0, 2]]
    return out


@lru_cache(maxsize=1)
def weights():
    doc = json.loads((ROOT / "weights.json").read_text())
    return {
        int(level): {
            key: np.array(values, "f") / scale
            for key, scale in (("mean", 4096), ("factor", 256), ("shared", 256))
            for values in [record[key]]
        }
        for level, record in doc.items()
    }


def prediction(coarse):
    level = len(coarse)
    x, code, vertical = features(neighborhood(coarse))
    params = weights()[level]
    shape = (*coarse.shape[:2], 3, *coarse.shape[2:])
    detail = np.empty(shape, "f")
    for k, transform in enumerate(params["mean"]):
        mask = code == k
        batch = x[mask]
        detail[mask] = batch @ transform if coarse.ndim == 2 else transform.T @ batch
    return detail, params["factor"][code], vertical
