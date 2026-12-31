"""Six orthographic RGB silhouettes in the canonical 32-cell cube.

Cameras look toward the origin from +Z, -Z, +X, -X, +Y and -Y.
Side cameras have +Y up. The overhead pair has +X to the right. Opposite
cameras duplicate silhouette information after undoing their reflection.
There is no texture, depth shading, point identifier, antialiasing or padding.
"""

import numpy as np
from scipy.ndimage import convolve

from .observe import N, raster

BACKGROUND = 232
FOREGROUND = (51, 108, 161)


def photographs(xyz):
    """Rasterize a source cloud only at the synthetic camera boundary."""
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite N × 3 coordinates")
    x, y, z = raster(xyz).T
    rgb = np.full((6, N, N, 3), BACKGROUND, np.uint8)
    rgb[0, N - 1 - y, x] = FOREGROUND
    rgb[1, N - 1 - y, N - 1 - x] = FOREGROUND
    rgb[2, N - 1 - y, N - 1 - z] = FOREGROUND
    rgb[3, N - 1 - y, z] = FOREGROUND
    rgb[4, z, x] = FOREGROUND
    rgb[5, N - 1 - z, x] = FOREGROUND
    return rgb


def _carve(rgb):
    rgb = np.asarray(rgb)
    if rgb.shape != (6, N, N, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected six 32 × 32 uint8 RGB views")
    hit = np.any(rgb != BACKGROUND, axis=-1)
    xy = (hit[0, ::-1, :] & hit[1, ::-1, ::-1]).T
    yz = hit[2, ::-1, ::-1] & hit[3, ::-1, :]
    xz = (hit[4] & hit[5, ::-1, :]).T
    return xy[:, :, None] & yz[None, :, :] & xz[:, None, :]


def _faces(hull):
    # First and last occupied bin along each ray, computed on the inferred
    # volume only. This reproduces rotate_data.shell in sorted XYZ order.
    exposed = np.zeros_like(hull)
    for axis in range(3):
        cells = np.moveaxis(hull, axis, 0)
        out = np.moveaxis(exposed, axis, 0)
        i, j = np.nonzero(cells.any(axis=0))
        out[cells.argmax(axis=0)[i, j], i, j] = True
        out[N - 1 - cells[::-1].argmax(axis=0)[i, j], i, j] = True
    return exposed


def _centers(shell):
    return (np.argwhere(shell) + 0.5) * (2 / N) - 1


def recover(rgb):
    """Return the six-face shell of the maximal silhouette-consistent hull."""
    return _centers(_faces(_carve(rgb)))


def strict(rgb):
    """Greedy smaller shell that preserves every supported silhouette pixel.

    Try removing sparse cells first, breaking ties in XYZ order. Each removal
    needs another witness on all three rays. This deterministic heuristic
    neither guarantees minimum size nor distinguishes a hidden concavity.
    """
    shell = _faces(_carve(rgb))
    support = convolve(
        shell.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant"
    )
    xy, yz, xz = shell.sum(axis=2), shell.sum(axis=0), shell.sum(axis=1)
    order = np.argsort(support[shell], kind="stable")
    for x, y, z in np.argwhere(shell)[order]:
        if xy[x, y] > 1 and yz[y, z] > 1 and xz[x, z] > 1:
            shell[x, y, z] = False
            xy[x, y] -= 1
            yz[y, z] -= 1
            xz[x, z] -= 1
    return _centers(shell)
