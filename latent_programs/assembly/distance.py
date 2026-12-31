"""Decode the predicted signed margin around sparse surface samples."""

import numpy as np
from scipy.ndimage import binary_fill_holes, map_coordinates

from .distance_fit import DEST, SCALE
from .local import SIDE, K, order
from .mesh import LEVEL
from .part_words import HALF_EXTENTS


class Distances:
    def __init__(self, path=DEST):
        with np.load(path) as weights:
            self.weights = weights["weights"].astype("f") / SCALE
            self.centers = weights["centers"].astype("f") / 8
            self.support = weights["support"]

    def predict(self, r, sub, *, mode="affine"):
        width = r[3:6] - r[:3] + 1
        q = np.abs(width[:, None] / 32 - HALF_EXTENTS).argmin(1)
        perm = order(np.r_[np.zeros(3), q])
        index = K if mode == "global" else int(r[-1])
        delta = np.log2(width[perm]) - self.centers[index]
        if mode == "constant":
            delta[:] = 0
        elif mode not in ("global", "affine"):
            raise ValueError("unknown field type")
        vector = np.r_[1.0, delta] @ self.weights[index]
        source = vector.reshape((SIDE,) * 3).transpose(np.argsort(perm))
        axes = [(np.arange(n) + 0.5) * SIDE / n - 0.5 for n in width * sub]
        dense = map_coordinates(
            source, np.meshgrid(*axes, indexing="ij"), order=1, mode="nearest"
        )
        return dense, {
            "id": index,
            "delta": delta.tolist(),
            "peak": float(dense.max()),
            "support": int(self.support[index])
            if index < K
            else int(self.support.sum()),
        }


def surface(dense, offset=0.0, holes=True):
    # Require a nonempty surface for all 5 addresses, even when the regression
    # predicts no level crossing. Record any changed threshold.
    level = min(offset, float(dense.max()) - 0.06)
    values = np.clip((dense - level) * 0.5 + LEVEL, 0.0, 2 * LEVEL)
    if holes:
        mask = values > LEVEL
        values[binary_fill_holes(mask) & ~mask] = 2 * LEVEL
    # Keep the isosurface between consecutive values to avoid zero-area triangles.
    values = (np.rint(values * (255 / (2 * LEVEL))) * (2 * LEVEL / 255)).astype("f")
    return values, level
