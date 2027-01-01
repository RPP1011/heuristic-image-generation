"""Keep short, pixel-aligned rectangular edges in the same raster cell."""

import numpy as np


def encode(outline, scale, offset, *, projected=None):
    """Quantize to the scene grid without shrinking a thin measured rectangle.

    The ownership rasterizer subtracts half a pixel before filling a closed
    polygon. An integral boundary belongs to the cell starting there. Nearest
    rounding can move it into the previous cell, shifting an entire row of
    a thin bar. When a scene grid step fits in one source pixel, round toward
    the inside of the original cell. Other outlines keep nearest rounding.
    """
    q = np.asarray(outline)
    scale = np.asarray(scale)
    coords = q * scale + offset if projected is None else projected
    if q.shape == (4, 2) and np.min(scale) >= 1 and np.min(np.ptp(q, axis=0)) <= 5:
        cells = np.rint(q)
        if (
            np.max(abs(q - cells)) < 1.0e-7
            and np.all((np.diff(cells, axis=0) == 0).sum(1) == 1)
            and len(set(map(tuple, cells))) == 4
            and all(len(set(a)) == 2 for a in cells.T)
        ):
            return np.ceil(cells * scale + offset - 1.0e-8).astype(int).ravel().tolist()
    return np.rint(coords).astype(int).ravel().tolist()
