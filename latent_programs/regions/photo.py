"""Local color edits on arbitrary-size RGB photographs.

Example: edit_photo(pixels, "make the left red region blue")
Selection uses hue and location only. No semantic object recognition is implied.
The original photograph supplies the detail residual outside the latent RGB grid.
"""

import re

import numpy as np
from PIL import Image
from scipy import ndimage

from codec import color_code, rgb
from regions.palette import PALETTE, recolor


class EditRefused(ValueError):
    """The requested selection cannot be made unambiguously with these cues."""


# Degrees on the HSV hue wheel. Exclude very dark or weakly saturated pixels.
_HUES = {
    "red": (0, 15),
    "orange": (30, 14),
    "yellow": (57, 12),
    "green": (120, 35),
    "cyan": (180, 16),
    "blue": (230, 30),
    "purple": (275, 15),
    "magenta": (303, 12),
    "pink": (330, 15),
}
_SIDE = r"left|right|top|bottom"
_REQUEST = re.compile(
    r"(?:(?:make|turn|paint|recolou?r|change) )?(?:the )?"
    rf"(?:(?P<before>{_SIDE}) )?(?P<source>[a-z]+)"
    r"(?: (?:patch|spot|area|region|shape|part|object))?"
    rf"(?: (?:on|at) (?:the )?(?P<after>{_SIDE}))?"
    r" (?:to |into )?(?P<target>[a-z]+)"
)


def _instruction(text):
    match = _REQUEST.fullmatch(" ".join(text.lower().strip(" .!").split()))
    if not match or (match["before"] and match["after"]):
        raise EditRefused(
            "Specify one source hue, optionally one side, and a target color."
        )
    source, target = match["source"], match["target"]
    if source not in _HUES or target not in PALETTE or source == target:
        raise EditRefused("Use a supported source hue and a different palette tint.")
    return source, match["before"] or match["after"], target


def _select(image, source, side):
    hsv = np.asarray(Image.fromarray(image).convert("HSV"))
    center, radius = _HUES[source]
    distance = abs((hsv[..., 0].astype("f") * (360 / 255) - center + 180) % 360 - 180)
    valid = (distance < radius) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 50)
    labels, _ = ndimage.label(valid)  # 4-connected, separated even at diagonal contact
    counts = np.bincount(labels.ravel())
    size = max(4, int(np.ceil(valid.size * 0.001)))
    candidates = np.flatnonzero(counts[1:] >= size) + 1
    initial = len(candidates)
    if side and initial:
        axis = int(side in ("left", "right"))
        centers = np.asarray(ndimage.center_of_mass(valid, labels, candidates))
        position = (centers[:, axis] + 0.5) / valid.shape[axis]
        # A small dead zone keeps centered regions from triggering a side edit.
        candidates = candidates[
            position < 0.45 if side in ("left", "top") else position > 0.55
        ]
    if not len(candidates):
        raise EditRefused("No distinct matching region at that position.")
    if len(candidates) > 1:
        raise EditRefused("Multiple matching regions. Specify a more selective side.")
    mask = labels == candidates[0]
    if mask.sum() > valid.size / 2:
        raise EditRefused("Candidate covers most of the photograph.")
    return mask, initial


def edit_photo(image, text):
    """Return edited RGB uint8 pixels, native boolean mask and a JSON-compatible trace.

    Only hue descriptions are supported. Example forms include 'red to orange'
    and 'change the green patch on the right to navy'. Unknown or ambiguous
    descriptions raise EditRefused without modifying the source.
    """
    image = np.asarray(image)
    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("Expected a nonempty H x W x 3 uint8 RGB image.")
    source, side, target = _instruction(text)
    mask, count = _select(image, source, side)
    y, x = np.nonzero(mask)
    # Compute quantized base RGB from selected pixels only. Excluded pixels
    # must not skew an edge cell's color or get recolored by that cell.
    stride = (image.shape[1] + 3) // 4
    ids, indices = np.unique((y // 4) * stride + x // 4, return_inverse=True)
    weight = np.bincount(indices)
    raw = image[y, x].astype("f")
    means = np.stack(
        [np.bincount(indices, weights=ch) / weight for ch in raw.T], axis=1
    )
    cells = np.zeros((len(ids), 1, 5), dtype=np.uint8)
    cells[:, 0, :3] = color_code(means)
    tinted = recolor(cells, np.ones(cells.shape[:2]), target)
    shift = rgb(tinted[:, 0, :3]) - rgb(cells[:, 0, :3])
    out = image.copy()
    out[y, x] = np.rint(raw + shift[indices]).clip(0, 255).astype("uint8")
    return (
        out,
        mask,
        {
            "source": source,
            "target": target,
            "side": side,
            "components": count,
            "pixels": len(x),
            "cells": len(ids),
            "box_xyxy": [
                int(x.min()),
                int(y.min()),
                int(x.max() + 1),
                int(y.max() + 1),
            ],
        },
    )
