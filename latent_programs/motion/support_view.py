"""Recommend an observed camera for the second mark of a two-ray edit.

The estimate uses RGB patch agreement, front blockers in the reconstructed
cloud and camera parallax. No query images or extra depth measurements.
"""

import numpy as np

from . import anchor
from .ray_match import _cost
from .view3d import _sample


def choose(cloud, origin, radius, cams, images, click):
    """Return a source-list index (1..7) and inspectable scores for every view."""
    images = np.asarray(images)
    if len(cams) != 8 or images.shape != (8, 128, 128, 3) or images.dtype != np.uint8:
        raise ValueError("expected eight RGB byte frames and aligned cameras")
    click = np.asarray(click, float)
    path, stats = anchor.vote(cloud, origin, radius, cams[0], click)
    xyz = origin + (anchor.unpack(path)[0] - 127.5) * (radius / 128)
    rays = xyz - np.stack([c.center for c in cams])
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
    # Allow a modest depth error in the first click. Check agreement with
    # the patch on neighboring planes, discounting the more distant ones.
    offsets = np.linspace(-0.045, 0.045, 19)
    depths = stats["depth"] + radius * offsets
    dx, dy = np.mgrid[-3:4, -3:4]
    patch = click + np.column_stack((dx.ravel(), dy.ravel()))
    weights = np.exp(-((patch - click) ** 2).sum(-1) / 8)
    weights *= ((patch >= 0) & (patch <= 127)).all(-1)
    weights /= weights.sum()
    images = images.astype("f")
    ref = _sample(images[0], patch)[0]
    points = cams[0].center + cams[0].rays(patch)[None] * depths[:, None, None]
    views = []
    for j, cam in enumerate(cams[1:], 1):
        sine = float(np.linalg.norm(np.cross(rays[0], rays[j])))
        cosine = float(rays[0] @ rays[j])
        xy, z = cam.project(xyz)
        inside = bool(z > 0 and ((xy >= 1) & (xy < 127)).all())
        costs = _cost(ref, images[j], cam, points, weights)
        cost = float((costs + 8 * (offsets / 0.045) ** 2).min())
        # Only samples originating in this view can give an independent
        # warning that another surface is in front of the proposed point.
        own = cloud[(cloud[:, 5] >> 5) == j]
        pts = origin + (own[:, :3].astype("f") - 127.5) * (radius / 128)
        uv, depth = cam.project(pts)
        weight = np.exp(-np.sum((uv - xy) ** 2, axis=1) / 18) * (
            0.1 + ((own[:, 5] & 31) / 31) ** 2
        )
        blocked = float(
            weight[depth < z - 0.035 * radius].sum() / (0.15 + weight.sum())
        )
        # Prefer a useful baseline. Past ~20 degrees prioritize similar
        # viewing directions, since self-occlusion grows with rotation.
        parallax = min(1, sine / 0.35)
        score = parallax * np.exp(-1.6 * (1 - cosine) - cost / 30 - blocked)
        if sine < 0.12 or not inside:
            score *= 0.01
        views.append(
            {
                "index": j,
                "sine": sine,
                "cosine": cosine,
                "xy": xy.tolist(),
                "inside": inside,
                "cost": cost,
                "blocked": blocked,
                "score": float(score),
            }
        )
    winner = max(views, key=lambda row: row["score"])
    return winner["index"], {"path": path, "views": views}
