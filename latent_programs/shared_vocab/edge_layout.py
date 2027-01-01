"""Internal arrangement of edge directions, measured without stored appearance."""

import cv2 as cv
import numpy as np

DIRECTIONS = ("vertical", "rising", "horizontal", "falling")


def layout(gray, rects):
    """Measure axis and diagonal support independently in a four by four grid.

    Descriptors are transient. They cannot be read from the latent or used to
    draw a source observation. Each feature is invariant to contrast polarity.
    """
    if gray.ndim != 2:
        raise ValueError("Expected grayscale observations")
    q = np.asarray(rects, dtype=int).reshape(-1, 4)
    h, w = gray.shape
    lo = q[:, :2]
    hi = q[:, 2:]
    if (lo < 0).any() or (hi > (w, h)).any() or (hi <= lo).any():
        raise ValueError("Expected rectangles inside the image")
    cuts = lo[:, None, :] + ((hi - lo)[:, None, :] * np.arange(5)[None, :, None]) // 4
    x = cuts[:, None, :, 0]
    y = cuts[:, :, None, 1]
    g = cv.GaussianBlur(gray, (3, 3), 0.65)
    dx = cv.Sobel(g, cv.CV_32F, 1, 0)
    dy = cv.Sobel(g, cv.CV_32F, 0, 1)
    # Nearest of four unsigned edge orientations using the gradient normal.
    upright = abs(dx) > 2.414214 * abs(dy)
    flat = abs(dy) > 2.414214 * abs(dx)
    slope = ~(upright | flat)
    masks = (upright, slope & (dx * dy > 0), flat, slope & (dx * dy < 0))
    mag = np.minimum(np.abs(dx) + np.abs(dy), 384.0)
    hist = []
    for mask in masks:
        table = cv.integral(mask * mag, sdepth=cv.CV_64F)[y, x]
        hist.append(
            table[:, 1:, 1:]
            + table[:, :-1, :-1]
            - table[:, 1:, :-1]
            - table[:, :-1, 1:]
        )
    hist = np.stack(hist, axis=3)
    energy = hist.sum(axis=3)
    # A common floor discourages votes on isolated weak edges.
    avg = energy.mean(axis=(1, 2), keepdims=True)
    floor = 0.4 * avg + 8
    ratios = hist / (energy + floor)[:, :, :, None]
    strength = energy / (energy + avg + 8.0)
    out = {}
    for r in range(4):
        for c in range(4):
            stem = f"row{r + 1}_col{c + 1}_"
            out[stem + "relative_strength"] = strength[:, r, c].astype("f")
            for j, orientation in enumerate(DIRECTIONS):
                out[stem + orientation] = ratios[:, r, c, j].astype("f")
    return out
