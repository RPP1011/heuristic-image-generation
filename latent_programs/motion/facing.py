"""Visibility from local stereo geometry and source support, with no target RGB."""

import numpy as np

from .anchor import unpack


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def predict(cloud, origin, radius, cams, target, path):
    """Return a facing score in [0,1] and its inputs. This is not a calibrated probability."""
    key, _ = unpack(path)
    if len(cams) != 8 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("expected eight source cameras and positive radius")
    xyz = np.asarray(origin) + (key - 127.5) * (radius / 128)
    rays = _unit(np.stack([c.center for c in cams]) - xyz)
    query = _unit(target.center - xyz)
    delta = cloud[:, :3].astype(float) - key
    d2 = np.sum(delta**2, axis=1)
    near = d2 < 20**2
    delta = delta[near]
    confidence = (cloud[near, 5] & 31) / 31.0
    source = cloud[near, 5] >> 5
    weights = (0.1 + confidence**2) * np.exp(-d2[near] / (2 * 6**2))
    # Each camera seeing points near this address casts one saturating vote.
    # Subtract typical support so a dense arc of cameras does not look
    # like an outward surface direction. Give the original click two votes.
    mass = np.bincount(source, weights, minlength=8)
    votes = mass / (mass + 1.5)
    direction = _unit(2 * rays[0] + (votes - votes.mean()) @ rays)

    # Estimate a tangent plane only if points span two independent axes.
    # Resolve its sign using the click and observing views.
    w = weights / max(weights.sum(), 1e-12)
    interior = w @ delta
    delta = delta - interior
    values, vectors = np.linalg.eigh((delta * w[:, None]).T @ delta)
    normal = vectors[:, 0]
    if normal @ direction < 0:
        normal *= -1
    reliability = (values[1] - values[0]) / (values[1] + 1)
    # Use the displacement away from dense local material as an extra
    # outward direction at corners, where a plane fit can be ill-defined.
    outward = -interior / max(2.0, np.linalg.norm(interior))
    facing = _unit(direction + reliability * normal + 0.7 * outward)
    cosine = float(rays[0] @ query)
    # A 0.5 decision needs more than grazing incidence. A monotone scale
    # keeps back-facing directions distinguishable when ranking views.
    score = float(np.interp(facing @ query, [-1, 1 / 3, 1], [0, 0.5, 1]))
    return score, {
        "cosine": cosine,
        "mass": mass.tolist(),
        "direction": direction.tolist(),
        "normal": normal.tolist(),
        "planarity": float(reliability),
        "facing": facing.tolist(),
        "outward": outward.tolist(),
        "cos_direction": float(direction @ query),
        "cos_normal": float(normal @ query),
    }
