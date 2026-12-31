"""A pair of quantized log-brightness coefficients attached to the scene."""

import numpy as np


def profile(x, y):
    """Coordinates relative to the lower extent, in width and area-root units."""
    x = np.minimum(abs(x), 5)
    y = np.minimum(abs(y), 5)
    return np.exp(-((x / 0.425) ** 4 + (y / 0.088) ** 2)), np.exp(
        -((x / 0.58) ** 2 + (y / 0.235) ** 2)
    )


def apply(canvas, z):
    from .geometry import check, corners

    a, b = [check(i, -4096, 4096) / 4096 for i in z["surface"]]
    y, x = np.ogrid[: len(canvas), : len(canvas)]
    illumination = np.zeros(canvas.shape[:2], "f")
    for g in z["groups"][1:]:
        quads = [
            corners(g, n, z["shared"].get(str(n["type"]), {}))
            for n in g["parts"]
            if n.get("opacity", 31) >= 16
        ]
        if not quads:
            continue
        pts = np.vstack(quads)
        left, top = pts.min(0).astype(float)
        right, bottom = pts.max(0).astype(float)
        width = max(1, right - left)
        size = np.sqrt(width * max(1, bottom - top))
        dx = (x + 0.5 - 0.5 * (left + right)) / width
        dy = (y + 0.5 - bottom) / size
        inner, outer = profile(dx, dy)
        illumination += a * inner + b * outer
    canvas *= np.exp(illumination.clip(-0.8, 0.45))[..., None]
