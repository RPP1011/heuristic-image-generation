"""Shared, quantized correction at the output of the RGB5 codec."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path("run/quality/filter/weights.json")
BINS = [8, 24, 64]


def symmetry(y, x):
    coords = np.arange(25).reshape(5, 5)
    if x > 1:
        coords = coords[:, ::-1]
        x = 3 - x
    if y > 1:
        coords = coords[::-1]
        y = 3 - y
    if x < y:
        coords = coords.T
        x, y = y, x
    return y + x, coords.ravel()


def contrast(im):
    gray = ((im.astype(np.int32) * [1, 2, 1]).sum(2) // 4).astype("uint8")
    h = cv2.dilate(gray, np.ones((3, 3), "uint8")) - cv2.erode(
        gray, np.ones((3, 3), "uint8")
    )
    return np.digitize(h, BINS)


def windows(im):
    padded = np.pad(im.astype(np.int16), ((2, 2), (2, 2), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (5, 5), axis=(0, 1))


@lru_cache(maxsize=1)
def table():
    raw = np.asarray(json.loads(WEIGHTS.read_text())["taps"], dtype=np.int32)
    full = np.zeros((4, 4, 4, 25), np.int32)
    for y, x in np.ndindex(4, 4):
        k, perm = symmetry(y, x)
        full[y, x][:, perm] = raw[k]
    return full


def apply(im):
    code = contrast(im)
    h, w = code.shape
    taps = table()[np.arange(h)[:, None] % 4, np.arange(w) % 4, code]
    values = windows(im).reshape(h, w, 3, 25)
    correction = np.einsum("ijck,ijk->ijc", values, taps, dtype=np.int32)
    return (im + (correction + 2048) // 4096).clip(0, 255).astype("uint8")
