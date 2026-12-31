"""Compute a reusable edit address from two corresponding source pixels."""

import numpy as np

from . import anchor


def triangulate(a, b, first, second, origin, radius):
    """Least-squares closest approach of two positive rays, quantized midpoint."""
    u, v = np.asarray([first, second], float)
    if (
        u.shape != (2,)
        or not np.isfinite([u, v]).all()
        or np.any(np.abs([u - 63.5, v - 63.5]) > 63.5)
    ):
        raise ValueError("expected two in-frame pixels")
    rays = np.stack([a.rays(u), b.rays(v)])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    sine = float(np.linalg.norm(np.cross(*rays)))
    if sine < 0.1:
        raise ValueError("too little parallax")
    distances = np.linalg.lstsq(
        np.column_stack([rays[0], -rays[1]]), b.center - a.center, rcond=None
    )[0]
    if min(distances) <= 0:
        raise ValueError("intersection behind the camera")
    p, q = np.stack([a.center, b.center]) + rays * distances[:, None]
    gap = float(np.linalg.norm(p - q) / radius)
    if gap > 0.08:
        raise ValueError("rays disagree")
    return anchor.center((p + q) / 2, origin, radius), {
        "sine": sine,
        "gap": gap,
        "distances": distances.tolist(),
    }
