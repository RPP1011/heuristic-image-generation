"""Estimate query-camera obstruction for every code before any edits.

An obstruction is a ranking in [0,1], not a calibrated probability. Outside
the query camera points have obstruction one and receive no rendering weight.
The point order and the original edit membership never change.
"""

import numpy as np
from scipy.spatial import cKDTree


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def prepare(cloud, origin, radius, cams, target):
    """Return all point obstruction scores in cloud order and a short trace."""
    if len(cams) != 8 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("expected eight source cameras and positive radius")
    pts = np.asarray(origin) + (cloud[:, :3].astype("f") - 127.5) * (radius / 128)
    xy, z = target.project(pts)
    keep = (z > 0) & ((xy >= 0) & (xy < 128)).all(axis=1)
    n = int(keep.sum())
    result = np.ones(len(cloud), dtype="f")
    k = min(n, 32)
    trace = {"projected": n, "outside": len(cloud) - n, "neighbors": k}
    if n < 2:
        result[keep] = 0
        return result, trace
    centers = np.stack([cam.center for cam in cams])
    source = cloud[keep, 5] >> 5
    confidence = (cloud[keep, 5] & 31).astype("f") / 31
    query = _unit(pts[keep] - target.center)
    observed = _unit(pts[keep] - centers[source])
    cosine = np.sum(query * observed, axis=1).clip(-1, 1)
    weight = (0.08 + confidence**2) * np.exp(-2 * (1 - cosine))

    # Bound work in dense areas. A point cannot corroborate itself.
    uv = xy[keep]
    depth = z[keep] / radius
    distances, idx = cKDTree(uv).query(uv, k=k, distance_upper_bound=6)
    d2 = distances.astype("f") ** 2
    idx = np.minimum(idx, n - 1)
    local = np.exp(-d2 / 8) * weight[idx]
    local[idx == np.arange(n)[:, None]] = 0
    gap = depth[:, None] - depth[idx]

    # Require adjacent evidence on the same layer as each blocker. An
    # isolated near sample can otherwise hide everything on its ray.
    support = (local * np.exp(-0.5 * (gap / 0.02) ** 2)).sum(1)
    trust = support / (support + 0.5)
    local *= trust[idx]
    # Smooth ramp from one to five lattice steps in front. More distant
    # points behind the current one should not cancel a foreground layer.
    front = np.clip((gap * 128 - 1) / 4, 0, 1)
    behind = np.maximum(0, -gap - 0.02) / 0.04
    local /= 1 + behind**2
    score = (local * front).sum(1) / (0.2 + local.sum(1))
    result[keep] = score
    trace.update(mean=float(score.mean()), blocked=int((score >= 0.5).sum()))
    return result, trace
