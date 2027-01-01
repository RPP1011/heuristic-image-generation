"""Identify a shared support under place settings from edge and arc measurements."""

import numpy as np

from . import radial_shape, table_shape, terrain_shape


def curves(g):
    seeds = radial_shape.peaks(g, limit=12)
    if not seeds:
        return np.empty((0, 20))
    a = table_shape._radial(g, [(x, y, d, k, 0, 0) for _, x, y, d, k in seeds])
    return np.column_stack([a, [s for s, *_ in seeds]])


def arcs(g, rows):
    if not len(rows):
        return np.zeros(4 * 21 + 3)
    chosen = []
    for r in rows:
        x, y, d, k, *_ = r
        if any(np.hypot(x - u, y - v) < 0.83 * (d + s) for u, v, s, *_ in chosen):
            continue
        chosen.append(r)
    a = np.stack(chosen)
    w, h = g.shape[::-1]
    x, y, d, k = a[:, :4].T
    strength = a[:, -1]
    r = np.column_stack(
        [
            np.minimum(x, w - x) / w,
            y / h,
            d / w,
            k,
            a[:, 6:],
            d * k / h,
            d * d * k / (w * h),
            strength * k,
        ]
    )
    return np.r_[
        r[0],
        r.mean(0),
        r.max(0),
        r.std(0),
        len(r),
        sum(d * d * k) / (w * h),
        sum(strength > 0.46),
    ]


def bands(g, rows):
    q = terrain_shape.grid(g)
    levels = terrain_shape.levels(q)
    v = np.arange(10) + 0.5
    if len(rows):
        _x, y, d, k = rows[:, :4].T
        residual = v[:, None] - 0.5 - 10 * y / len(g)
        radii = 10 * d * k / len(g)
        dist = abs(residual) / (radii + 1)
        support = (rows[:, -1] - 0.3).clip(min=0)
        near = np.maximum(0, 1 - dist)
        features = [
            near @ support,
            (dist < 1).sum(1),
            near.max(1),
            np.maximum(0, 1 - abs(residual + radii)).max(1),
        ]
    else:
        features = [np.zeros(10)] * 4
    return np.column_stack([levels, *features]).astype("f").astype(float)


def support(g, rows):
    """Find distinct, spatially separated rims with texture on the inner side."""
    h, w = g.shape
    chosen = []
    for row in rows:
        x, y, r, _k = row[:4]
        if not (0.055 * w < r < 0.285 * w and y > 0.18 * h and row[18] > 0.8):
            continue
        if any(np.hypot(x - u, y - v) < 0.85 * (d + r) for u, v, d, *_ in chosen):
            continue
        chosen.append(row)
    if len(chosen) < 2:
        return
    a = np.stack(chosen)
    (
        _sector,
        angular,
        radial,
        strength,
        _polar,
        _rear,
        _inner,
        _outer,
        raised,
        uniform,
        flat,
        texture,
        _visible,
        score,
    ) = a[:, 6:].T
    value = (
        score
        + 0.18 * raised
        + 0.13 * strength
        + 0.11 * (radial + angular)
        - 0.25 * uniform
        - 0.10 * abs(flat - texture)
    )
    order = np.argsort(-value)[:3]
    first, second, *extra = value[order]
    confidence = second + 0.5 * first + 0.3 * (extra[0] if extra else 0.25)
    if second < 0.39 or confidence < 0.78:
        return
    return confidence, a[order, :2] / [w, h]


def detect(gray, ctx, params):
    """Fit a broad table with a visible far edge behind multiple settings."""
    h, w = gray.shape
    rows = curves(gray)
    if len(rows) < 2:
        return
    # A dominant object may be a whole plate seen close up.
    if np.any((rows[:, 2] > 0.32 * w) & (rows[:, -1] > 0.48)):
        return
    evidence = support(gray, rows)
    if evidence is None:
        return
    strength, centers = evidence
    radial = arcs(gray, rows).astype("f").astype(float)
    x = np.r_[ctx, radial]
    meal, shape, boundary, desk = params
    likelihood = float(terrain_shape.evaluate(x, meal))
    if likelihood < 1.3 or terrain_shape.evaluate(x, desk) >= 2:
        return
    confidence = (
        likelihood
        + 0.15 * float(terrain_shape.evaluate(radial, shape))
        + 2 * (strength - 1)
    )
    if confidence < 1.85:
        return
    z = terrain_shape.evaluate(bands(gray, rows), boundary)
    cost = np.cumsum(z[::-1])[::-1]
    prob = np.exp((cost - cost.max()) * 2)
    start = float(prob @ np.arange(10) / prob.sum() / 10)
    if not 0.28 <= start <= 0.675:
        return
    visible = centers[centers[:, 1] > start - 0.05, 0]
    if len(visible) < 2 or np.ptp(visible) < 0.24:
        return
    # Avoid confusing a row of solid round objects with hollow vessels.
    x, y, r = rows[:, :3].T
    below = (y > start * h - 0.4 * r) & (r < 0.30 * w) & (rows[:, 18] > 0.8)
    rim = rows[:, 14] + 0.5 * rows[:, 9] - 0.4 * rows[:, 15]
    if not np.any(below & (rim >= 0.58) & (rows[:, 15] < 0.32)):
        return
    return terrain_shape.edge(gray, start) / [w, h], {
        "fit": round(confidence, 5),
        "depth": round(start, 5),
        "settings": len(visible),
    }
