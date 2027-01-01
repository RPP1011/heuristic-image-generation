"""Measure outline support across gaps without assuming an object class."""

from functools import lru_cache

import cv2 as cv
import numpy as np


@lru_cache(maxsize=16)
def _lattice(h, w):
    """Sparsely sample scales and aspect ratios in normalized coordinates."""
    cells = []
    bands = []
    start = 0
    for base in (7, 11, 17, 25, 36, 52, 76, 110, 158):
        for factor in (1, 1.55, 2.55, 0.645, 0.392):
            dx = round(base * np.sqrt(factor))
            dy = round(base / np.sqrt(factor))
            if dx > w or dy > h:
                continue
            x = (
                np.linspace(0, w - dx, 1 + int(np.ceil((w - dx) / max(2, 0.29 * dx))))
                .round()
                .astype(int)
            )
            y = (
                np.linspace(0, h - dy, 1 + int(np.ceil((h - dy) / max(2, 0.29 * dy))))
                .round()
                .astype(int)
            )
            a, b = np.meshgrid(x, y)
            cells.append(np.column_stack([z.ravel() for z in (a, b, a + dx, b + dy)]))
            bands.append((start, start + a.size, a.shape))
            start += a.size
    return (np.vstack(cells) if cells else np.empty((0, 4), int)), bands


def search(gray, count, *, control=False):
    """Return candidate rectangles with inclusive starts and exclusive ends.

    Measure gradient across each side in a narrow strip. A supported border
    can enclose a textured object even when its contour is interrupted.
    """
    if count < 0 or gray.ndim != 2:
        raise ValueError("Expected a grayscale image and a nonnegative count")
    h, w = gray.shape
    rects, bands = _lattice(h, w)
    if not count or not len(rects):
        return np.empty((0, 4), int)
    if control:
        # Same scales and same number of proposals, independent of content.
        slices = [np.arange(a, b) for a, b, _ in bands]
        rng = np.random.default_rng(711)
        order = np.argsort(
            np.concatenate([rng.permutation(len(s)) for s in slices]), kind="stable"
        )
        return rects[order[:count]]
    g = cv.GaussianBlur(gray, (3, 3), 0.7)
    gx = abs(cv.Sobel(g, cv.CV_32F, 1, 0))
    gy = abs(cv.Sobel(g, cv.CV_32F, 0, 1))

    def average(field):
        t = cv.integral(field, sdepth=cv.CV_64F)

        def avg(x, y, r, b):
            return (t[y, x] + t[b, r] - t[y, r] - t[b, x]) / ((r - x) * (b - y))

        return avg

    vertical = average(np.minimum(gx, 180))
    horizontal = average(np.minimum(gy, 180))
    a, t, r, b = rects.T
    dx, dy = r - a, b - t
    sx, sy = np.maximum(1, dx // 10), np.maximum(1, dy // 10)
    left = vertical(np.maximum(0, a - sx), t, a + sx, b)
    right = vertical(r - sx, t, np.minimum(w, r + sx), b)
    top = horizontal(a, np.maximum(0, t - sy), r, t + sy)
    bottom = horizontal(a, b - sy, r, np.minimum(h, b + sy))
    outer = (
        np.maximum(0, a - 2 * sx),
        np.maximum(0, t - 2 * sy),
        np.minimum(w, r + 2 * sx),
        np.minimum(h, b + 2 * sy),
    )
    background = (vertical(*outer) + horizontal(*outer)) * 0.5
    weighted = np.sqrt((left + 5) * (right + 5) * (top + 5) * (bottom + 5))
    quality = (weighted / (background + 8) ** 1.62).astype("f")
    # Reserve candidates for each scale and aspect before pooling. Local
    # maxima limit the tendency of a single textured patch to fill the list.
    groups = []
    for lo, hi, shape in bands:
        q = quality[lo:hi].reshape(shape)
        active = np.flatnonzero(q == cv.dilate(q, np.ones((3, 3), "u1")))
        order = active[np.argsort(-q.ravel()[active], kind="stable")]
        groups.append(order + lo)
    peaks = np.concatenate(groups)
    priority = np.concatenate([np.arange(len(g)) for g in groups])
    order = peaks[np.lexsort((-quality[peaks], priority))]
    if len(order) < count:
        spare = np.ones(len(rects), bool)
        spare[order] = False
        other = np.flatnonzero(spare)
        order = np.r_[order, other[np.argsort(-quality[other], kind="stable")]]
    return rects[order[:count]]
