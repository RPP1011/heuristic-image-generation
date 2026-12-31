"""Observed depth and calibrated RGB cameras. No reference geometry here."""

import numpy as np

from .data import frames


def unproject(d, pose, f, step=4):
    n = d.shape[0]
    y, x = np.nonzero(d[::step, ::step])
    y *= step
    x *= step
    local = np.stack(
        [(x + 0.5 - n / 2) / f, (n / 2 - y - 0.5) / f, -np.ones(len(y))], -1
    )
    pts = (local * (d[y, x, None] / 1000)) @ pose[:3, :3].T + pose[:3, 3]
    return pts, y, x


def capture(name, state, n, color=False):
    """Use the first n train poses only. Color comes exclusively from state A."""
    points = []
    maps = []
    for i, (image, pose, f, z) in enumerate(frames(name, state, n=n, color=color)):
        xyz, y, x = unproject(z, pose, f)
        rgb = (
            image[y, x, :3][:, ::-1]
            if color and state == "start"
            else np.zeros((len(x), 3))
        )
        points.append(np.column_stack([xyz, rgb, np.full(len(x), i)]))
        maps.append((pose, f, z))
    pts = np.concatenate(points)
    # Stratify by voxel, then fix a maximum inference budget.
    rng = np.random.default_rng(7)
    rng.shuffle(pts, axis=0)
    key = np.rint(pts[:, :3] / 0.007).astype(np.int32)
    _, idx = np.unique(key, axis=0, return_index=True)
    rng.shuffle(idx)
    return pts[idx[:16384]], maps


def visibility(points, maps):
    """Count cameras that place a sample in empty space or on a surface."""
    votes = np.zeros((len(points), 3), int)
    for pose, f, depth in maps:
        xyz = (points - pose[:3, 3]) @ pose[:3, :3]
        z = -xyz[:, 2]
        uv = np.floor(xyz[:, :2] * [f, -f] / z[:, None] + depth.shape[0] / 2).astype(
            int
        )
        inside = (z > 0) & (uv >= 0).all(1) & (uv < depth.shape[0]).all(1)
        x, y = uv.clip(0, len(depth) - 1).T
        d = depth[y, x] / 1000
        votes[:, 0] += inside & ((d == 0) | (d > z + 0.016))
        votes[:, 1] += inside & (np.abs(z - d) < 0.012)
        votes[:, 2] += inside
    return votes
