"""A 32-pixel orthographic rig. No semantic inputs."""

import numpy as np
from scipy.ndimage import gaussian_filter

N = 32
P = 32
K = 32


def raster(points):
    return np.clip(np.floor((points + 1) * (N / 2)), 0, N - 1).astype(np.int32)


def masks(points):
    """Black object on white background, binarized in two axis views."""
    x, y, z = raster(points).T
    result = np.zeros((2, N, N), bool)
    result[0, x, y] = True
    result[1, z, y] = True
    return result


def depth_shell(points):
    """Six range views. Each ray records only the closest occupied bin."""
    cells = raster(points)
    shell = np.zeros((N, N, N), bool)
    for axis in range(3):
        a, b, d = np.roll(cells, axis, axis=1).T
        lo = np.full((N, N), N)
        hi = np.full((N, N), -1)
        np.minimum.at(lo, (a, b), d)
        np.maximum.at(hi, (a, b), d)
        exposed = (d == lo[a, b]) | (d == hi[a, b])
        shell[tuple(cells[exposed].T)] = True
    return shell


def fields(points):
    shell = depth_shell(points)
    dense = gaussian_filter(shell.astype("f"), 0.72, mode="constant")
    return np.sqrt(dense).reshape(-1)


def signature(m):
    soft = gaussian_filter(m.astype("f"), (0, 0.85, 0.85), mode="constant")
    return soft.ravel() / max(np.linalg.norm(soft), 1e-6)
