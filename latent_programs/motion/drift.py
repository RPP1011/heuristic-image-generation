"""Isolate candidate moving support from quantized image-plane point motions."""

import numpy as np
from scipy.spatial import cKDTree

from . import crossing
from .program import colors


def camera_field(points, flow):
    """Robust per-view affine estimate. Disagreement downweights local motions."""
    x = np.column_stack([(points - 63.5) / 64, np.ones(len(points))])
    a = np.zeros((3, 2))
    a[2] = np.median(flow, axis=0)
    for _ in range(6):
        err = np.linalg.norm(flow - x @ a, axis=1)
        scale = max(0.35, 2.5 * np.median(err))
        weight = (1 + (err / scale) ** 2) ** -2
        a = np.linalg.solve(
            (x.T * weight) @ x + 1.0e-6 * np.eye(3), (x.T * weight) @ flow
        )
    return x @ a, a


def discover(program, index):
    """Find a compact region with a coherent departure from the camera motion."""
    if not 0 <= index < 8:
        raise ValueError("source index outside the eight observations")
    ids = np.flatnonzero(program.cloud[:, 5] >> 5 == index)
    if len(ids) < 64:
        raise ValueError("need at least 64 source points")
    uv, _ = crossing.project(
        program.cloud[ids], program.o, program.r, program.src[index]
    )
    flow = program.speed[ids].astype(float) / 8
    field, a = camera_field(uv, flow)
    residual = flow - field
    mag = np.linalg.norm(residual, axis=1)
    col = colors(program.cloud[ids]).astype(float)
    # Reward local agreement in residual direction and magnitude. Discount
    # boundary points with no complete neighborhood around them.
    dist, near = cKDTree(uv).query(uv, k=24)
    diff = np.linalg.norm(residual[near] - residual[:, None], axis=2)
    agree = np.exp(-0.5 * (diff / (0.55 + 0.30 * mag[:, None])) ** 2)
    w = np.exp(-0.5 * (dist / 5) ** 2)
    score = (w * agree).sum(1) * np.minimum(mag, 6)
    score *= np.clip(np.min(np.minimum(uv, 127 - uv), axis=1) / 10, 0.05, 1)
    seed = int(score.argmax())
    distance = np.linalg.norm(uv - uv[seed], axis=1)
    color = np.abs(col - col[seed]).mean(1)
    motion = np.linalg.norm(residual - residual[seed], axis=1)
    feature = (motion / (0.45 + 0.25 * mag[seed])) ** 2
    position = (distance / 10) ** 2
    appearance = (color / 6) ** 2
    order = {
        "group": position + feature + appearance,
        "color": position + appearance,
        "motion": position + feature,
        "nearest": position,
    }
    return {
        "seed": int(ids[seed]),
        "center": uv[seed].tolist(),
        "flow": flow[seed].tolist(),
        "drift": field[seed].tolist(),
        "residual": residual[seed].tolist(),
        "strength": float(score[seed]),
        "affine": a.tolist(),
        "sets": {k: ids[np.argsort(v, kind="stable")[:64]] for k, v in order.items()},
    }
