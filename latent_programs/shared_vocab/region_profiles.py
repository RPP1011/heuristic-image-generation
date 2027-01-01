"""Compare edge support inside a proposal to its surrounding frame."""

import cv2 as cv
import numpy as np


def profiles(gray, rects):
    """Describe a whole proposal and local support without using object labels."""
    q = np.asarray(rects, int).reshape(-1, 4)
    h, w = gray.shape
    x, y, r, b = q.T
    if (
        (x < 0).any()
        or (y < 0).any()
        or (r > w).any()
        or (b > h).any()
        or (x >= r).any()
        or (y >= b).any()
    ):
        raise ValueError("Expected nonempty boxes within the frame")
    dx, dy = r - x, b - y
    mx, my = (x + r) // 2, (y + b) // 2
    sx, sy = np.maximum(1, dx // 5), np.maximum(1, dy // 5)
    a, t, u, v = (
        np.maximum(x - sx, 0),
        np.maximum(y - sy, 0),
        np.minimum(w, r + sx),
        np.minimum(h, b + sy),
    )
    g = cv.GaussianBlur(gray, (3, 3), 0.7)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1)
    mag = cv.magnitude(gx, gy)
    out = {}

    def field(data):
        integ = cv.integral(data, sdepth=cv.CV_64F)

        def count(x, y, r, b):
            return integ[b, r] - integ[b, x] - integ[y, r] + integ[y, x]

        return count

    for name, values in [
        ("energy", mag),
        ("turns", (cv.Canny(g, 35, 90) > 0).astype("u1")),
    ]:
        count = field(values)
        whole = count(x, y, r, b)
        # Inner and outer rings, excluding the one-pixel boundary.
        mid = count(x + sx, y + sy, r - sx, b - sy)
        thick = whole - mid
        halo = count(a, t, u, v) - whole
        external = count(0, 0, w, h) - whole
        out[name + "_margin"] = thick / (whole + 1)
        out[name + "_escape"] = halo / (whole + halo + 1)
        out[name + "_share"] = whole / (whole + external + 1)
        out[name + "_balance"] = abs(whole - 2 * count(x, y, mx, b)) / (whole + 1)
        out[name + "_rise"] = count(x, y, r, my) / (whole + 1)
        out[name + "_density"] = whole / (dx * dy)
        out[name + "_above"] = count(a, t, u, y) / np.maximum(1, (u - a) * (y - t))
        out[name + "_below"] = count(a, b, u, v) / np.maximum(1, (u - a) * (v - b))
        out[name + "_outer"] = halo / np.maximum(1, (u - a) * (v - t) - dx * dy)
        out[name + "_background"] = external / np.maximum(1, w * h - dx * dy)
    # Unsigned edge directions and compact support within a coarse local grid.
    amount = field(mag)(x, y, r, b) + 1
    for name, f in [
        ("horizontal", abs(gy) > 2 * abs(gx)),
        ("vertical", abs(gx) > 2 * abs(gy)),
        ("oblique", gx * gy > 0),
    ]:
        out[name + "_fraction"] = field(f * mag)(x, y, r, b) / amount
    total = field(mag)
    for j, key in enumerate(("upper", "middle", "lower")):
        low, high = y + j * dy // 3, y + (j + 1) * dy // 3
        band = total(x, low, r, high)
        core = total(x + dx // 3, low, r - dx // 3, high)
        out[key + "_band"] = band / amount
        out[key + "_central"] = core / (band + 1)
        out[key + "_asymmetry"] = abs(band - 2 * total(x, low, mx, high)) / (band + 1)
    return {k: np.asarray(v, "f") for k, v in out.items()}
