"""Local brightness and edge comparisons relative to a candidate head diameter."""

import json
from functools import lru_cache

import cv2
import numpy as np

from .profile_shape import HERE


def grid(gray, x, y, d):
    # Five sites per diameter. Examine the crown, the jaw, then shoulder attachment.
    t = np.arange(-16, 17, dtype="f") / 10
    u, v = np.meshgrid(t, t + 0.6)
    p = cv2.remap(
        gray,
        (x + d * u).astype("f"),
        (y + d * v).astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    blurred = cv2.GaussianBlur(p, (5, 5), 1)
    dy, dx = np.gradient(blurred)
    smooth = cv2.GaussianBlur(p, (9, 9), 2.1)
    maps = np.stack(
        [blurred, smooth, abs(dx), abs(dy), abs(dx) + abs(dy), blurred - smooth]
    )
    h = cv2.GaussianBlur(maps.transpose(1, 2, 0), (3, 3), 0.85)[
        2:-2:2, 2:-2:2
    ].transpose(2, 0, 1)
    return h / (h.std(axis=(1, 2), keepdims=True) + 1.5)


@lru_cache(maxsize=1)
def rules():
    data = json.loads((HERE / "profile_checks.json").read_bytes())
    test = np.array(data["tests"])
    return (
        test[:, 0].astype("i"),
        test[:, 1].astype("i"),
        test[:, 2] / data["units"],
        test[:, 3] / data["units"],
    )


def votes(gray, x, y, d):
    h = grid(gray, x, y, d)
    a, b, threshold, w = rules()

    def evaluate(v):
        flat = v.ravel()
        return np.where(flat[a] - flat[b] > threshold, w, -w)

    return (evaluate(h) + evaluate(h[:, :, ::-1])) * 0.5
