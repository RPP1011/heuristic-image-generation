"""Known intrinsics, radial depth at t and camera extrinsics in Kubric units."""

import numpy as np
from scipy.spatial.transform import Rotation

from .forecast import PIXELS, norm

GRID = PIXELS[2::4, 2::4]


def project(depth, focal, position, rotation, target_pos, target_rot):
    xy = (GRID - 63.5) * [1, -1]
    ray = np.dstack((xy, np.full(depth.shape, -focal)))
    world = (ray * (depth / norm(ray))[..., None]) @ rotation.T + position
    camera = (world - target_pos) @ target_rot
    uv = camera[..., :2] * [-focal, focal] / camera[..., 2:] + 63.5
    return uv - GRID


def rotations(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1)).as_matrix()


def assisted(depth, focal, positions, quats, obs):
    a, b = positions
    u, v = rotations(quats)
    previous = -project(depth, focal, b, v, a, u)
    camera = project(depth, focal, b, v, 2 * b - a, v @ u.T @ v)
    residual = obs["flow"] - previous
    use = obs["valid"] & (norm(residual) > 0.5)
    return camera, camera + np.where(use[..., None], residual, 0)
