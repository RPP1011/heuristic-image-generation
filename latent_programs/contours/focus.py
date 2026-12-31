"""Compile a defocused, editable context using only the fitted mixture parameters."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from discovery.geometry import basis, body, component
from quality.generate import main

from .generate import ROOT as BASE
from .generate import plan as sharp

ROOT = BASE / "focus"


@lru_cache(maxsize=1)
def links():
    with np.load(Path("run/discovery/neighbors.npz")) as f:
        return f["part"].reshape(64, 8, 64)


def lens(linear, radius):
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    k = np.clip(radius + 0.5 - np.hypot(y, x), 0, 1).astype("f")
    return cv2.filter2D(linear, -1, k / k.sum())


def defocus(background):
    from discovery.learn import quantize

    nodes = background["parts"]
    bank = basis()[0]
    offset = np.array([p["rgb"] for p in nodes], "f")
    amp = np.array([p["gain"] for p in nodes], "f")
    signs = bank[[p["type"] for p in nodes]].reshape(-1, 16, 1)
    cells = offset[:, None, :] + amp[:, None, :] * signs
    radiance = (
        cells.reshape(32, 32, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(128, 128, 3)
        / 31
    ).clip(0, 1) ** 2.2
    y = np.linspace(0, 1, 128, dtype="f")[:, None, None] ** 2.2
    field = (1 - y) * lens(radiance, 8) + y * lens(radiance, 3)
    # Pool across azimuth to temper residual evidence of a second subject.
    bias = np.median(field, axis=1, keepdims=True)
    light = 0.77 * field + 0.23 * bias
    image = np.power(light.clip(0, 1), 1 / 2.2) * 255
    ctx = quantize(image, np.ones((128, 128), "f"), links(), bank.reshape(64, 16))
    return body(
        128,
        128,
        [
            component(
                ctx[y, x, 0],
                x * 8 - 124,
                y * 8 - 124,
                8,
                8,
                0,
                ctx[y, x, 1:4],
                ctx[y, x, 4:7],
            )
            for y, x in np.ndindex(32, 32)
        ],
    )


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = sharp(prompt, seed, lessons, corrected=corrected)
    z["groups"][0] = defocus(z["groups"][0])
    return z


if __name__ == "__main__":
    main(plan)
