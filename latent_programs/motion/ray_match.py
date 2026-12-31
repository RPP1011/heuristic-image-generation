"""Estimate one clicked world point by multiview patch agreement along its ray.

The source camera defines axial depth. The optical-axis intersection supplies
a weak, explicit prior for flat colors or clicks hidden from other cameras.
"""

import numpy as np

from .view3d import _sample


def _cost(src, image, camera, points, weights):
    uv, z = camera.project(points)
    valid = (z > 0) & ((uv >= 0) & (uv <= 127)).all(-1)
    values = _sample(image, uv)
    w = weights * valid
    coverage = w.sum(1)
    w /= np.maximum(coverage[:, None], 1e-6)
    delta = values - src
    bias = (w[..., None] * delta).sum(1)
    contrast = np.abs(delta - bias[:, None]).mean(-1)
    raw = np.abs(delta).mean(-1)
    cost = (w * np.minimum(0.5 * raw + 0.5 * contrast, 60)).sum(1)
    cost += 0.25 * np.minimum(raw[:, len(src) // 2], 60)
    return np.where((coverage > 0.55) & valid[:, len(src) // 2], cost, 90)


def locate(frames, cameras, origin, radius, click):
    """Return XYZ in world coordinates and a JSON trace. Click is (u,v) in view 0."""
    frames = np.asarray(frames)
    click = np.asarray(click, dtype="f")
    if (
        len(cameras) != 8
        or frames.shape != (8, 128, 128, 3)
        or frames.dtype != np.uint8
    ):
        raise ValueError("expected eight RGB byte images and cameras")
    if (
        click.shape != (2,)
        or not ((click >= 0) & (click <= 127)).all()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("invalid click or radius")
    src = cameras[0]
    base = float((np.asarray(origin) - src.center) @ src.rotation[:, 2])
    offsets = np.linspace(-0.4, 0.4, 201, dtype="f")
    depths = base + radius * offsets
    depths = depths[depths > 0.05 * radius]
    if not len(depths):
        raise ValueError("origin behind camera")
    dx, dy = np.mgrid[-3:4, -3:4].astype("f")
    patch = click + np.column_stack((dx.ravel(), dy.ravel()))
    images = frames.astype("f")
    ref = _sample(images[0], patch)[0]
    weights = np.exp(-((patch - click) ** 2).sum(-1) / 8)
    weights *= ((patch >= 0) & (patch <= 127)).all(-1)
    weights /= weights.sum()
    rays = src.rays(patch)
    axis = rays[len(rays) // 2]
    centers = src.center + axis * depths[:, None]
    details = []
    evidence = np.zeros(len(depths))
    for j, camera in enumerate(cameras[1:], 1):
        # A plane facing both viewing directions reduces foreshortening.
        direction = centers - camera.center
        bisector = direction / np.maximum(
            np.linalg.norm(direction, axis=1, keepdims=True), 1e-6
        ) + axis / np.linalg.norm(axis)
        ratio = (bisector @ axis)[:, None] / np.maximum(bisector @ rays.T, 1e-5)
        points = src.center + rays[None] * (depths[:, None] * ratio)[..., None]
        cost = _cost(ref, images[j], camera, points, weights)
        baseline = float(np.linalg.norm(camera.center - src.center) / radius)
        # Compare against a typical different depth in this image, capping
        # agreement to limit each view's influence in repetitive texture.
        typical = min(36, float(np.median(cost)))
        support = np.clip((typical - cost) / (typical + 5), 0, 1)
        support *= np.exp(-0.65 * baseline**2 - cost / 24)
        evidence += support
        details.append((j, baseline, cost, support))
    penalty = 1.8 * ((depths - base) / radius) ** 2
    scores = evidence - penalty
    best = int(scores.argmax())
    # Margin against a separated peak of the penalized score, not a probability.
    alternatives = np.abs(depths - depths[best]) > 0.04 * radius
    runner = (
        int(np.where(alternatives, scores, -np.inf).argmax())
        if alternatives.any()
        else best
    )
    trace = {
        "depth": float(depths[best]),
        "origin_depth": base,
        "support": float(evidence[best]),
        "penalty": float(penalty[best]),
        "alternative_depth": float(depths[runner]),
        "margin": float(scores[best] - scores[runner]),
        "views": [
            {
                "index": j,
                "baseline": baseline,
                "depth": float(depths[cost.argmin()]),
                "cost": float(cost[best]),
                "vote": float(vote[best]),
            }
            for j, baseline, cost, vote in details
        ],
    }
    return src.center + depths[best] * src.rays(click), trace
