"""Scoring only. Follow a simulator surface point even behind another object."""

import numpy as np

from .cohesion import POINTS
from .geometry import rotations
from .support import lift


def project_tracks(scene, t, steps):
    f = scene["focal"]
    r = rotations(scene["quat"])
    p = scene["pose"]
    labels = scene["seg"][t, 2::4, 2::4].ravel()
    index = np.maximum(1, labels).astype(int) - 1
    d = scene["depth"][t, 2::4, 2::4].ravel()
    points = lift(POINTS, d, f, p[t], r[t])
    centers = scene["centers"]
    orient = rotations(scene["attitudes"].reshape(-1, 4)).reshape(-1, len(p), 3, 3)
    coords = np.einsum("ij,ijk->ik", points - centers[index, t], orient[index, t])
    positions = []
    visibility = []
    for j in range(t + 1, t + steps + 1):
        world = np.einsum("ij,ikj->ik", coords, orient[index, j]) + centers[index, j]
        cam = (world - p[j]) @ r[j]
        uv = cam[:, :2] * [-f, f] / cam[:, 2:] + 63.5
        x, y = np.rint(uv).astype(int).clip(0, 127).T
        inside = ((uv >= 0) & (uv < 128)).all(1) & (cam[:, 2] < 0)
        distance = np.linalg.norm(cam, axis=1)
        close = abs(scene["depth"][j, y, x] - distance) < 0.02 * distance
        visibility.append(
            inside & (labels > 0) & (scene["seg"][j, y, x] == labels) & close
        )
        positions.append(uv)
    return np.stack(positions), np.stack(visibility), labels
