"""Recover near dining surfaces from projected settings and side support."""

import cv2 as cv
import numpy as np

from . import lineup_shape, setting_shape, terrain_shape


def _surface(gray, rgb, depth):
    """Measure exposed patches along both sides of the proposed plane."""
    h, _w = gray.shape
    y = max(0, round(h * depth))
    patch = rgb[y:].astype("f")
    if patch.shape[0] < 6:
        return 0.0, 0.0, 0.0, 0.0
    # Average into a sparse grid to compare table material under different lighting.
    cells = cv.resize(patch, (14, 8), interpolation=cv.INTER_AREA)
    lum = cells.mean(2)
    chroma = cells - lum[..., None]
    tex = cv.resize(
        abs(gray[y:].astype("f") - cv.blur(gray[y:].astype("f"), (5, 5))),
        (14, 8),
        interpolation=cv.INTER_AREA,
    )
    outer = np.hstack([np.arange(3), np.arange(11, 14)])
    flat = (tex[:, outer] < 7).mean()
    smooth = (np.abs(np.diff(lum[:, outer], axis=0)) < 25).mean()
    colors = chroma[:, outer].reshape(-1, 3)
    dist = np.linalg.norm(colors[:, None] - chroma.reshape(1, -1, 3), axis=2)
    repeated = (dist < 14).mean(1).max()
    # Similar surface patches across both margins.
    left = chroma[:, :3].reshape(-1, 3)
    right = chroma[:, -3:].reshape(-1, 3)
    crossing = (np.linalg.norm(left[:, None] - right[None], axis=2) < 14).mean()
    return flat, smooth, repeated, crossing


def _rims(g, rows, depth):
    h, w = g.shape
    if not len(rows):
        return []
    best = []
    for r in rows:
        x, y, d, k = r[:4]
        if y / h < depth - 0.1 or d > 0.37 * w or r[18] < 0.80:
            continue
        if any(np.hypot(x - u, y - v) < 0.70 * (d + a) for u, v, a, *_ in best):
            continue
        # Raised lip, radial support and consistent perimeter.
        strength = r[14] + 0.50 * r[9] - 0.4 * r[15] + 0.25 * r[19]
        best.append((x, y, d, k, strength))
    return best


def _select(g, rgb, summary, bands, rows):
    meal, desk, shape = summary
    if meal < 1.75 or desk > 1.0 or len(rows) < 2:
        return []
    cost = np.cumsum(bands[::-1])[::-1]
    prob = np.exp((cost - cost.max()) * 2)
    depth = float(prob @ np.arange(10) / prob.sum() / 10)
    base = float(np.mean(bands[-3:]))
    if not 0.06 <= depth <= 0.71 or base < 1.4:
        return []
    arcs = _rims(g, rows, depth)
    if not arcs:
        return []
    r = max(a[-1] for a in arcs)
    count = sum(a[-1] > 0.28 for a in arcs)
    flat, smooth, repeat, across = _surface(g, rgb, depth)
    # A close single setting needs evidence of exposed surface on both sides.
    if max(flat, smooth) < 0.4 or repeat < 0.30 or across < 0.1:
        return []
    if r < 0.40 and (meal < 1.9 or across < 0.25 or len(arcs) < 2 or r < 0.12):
        return []
    if meal < 2.15:
        if across < 0.30 or repeat < 0.4 or smooth < 0.42:
            return []
        if shape < -0.7 and count < 2:
            return []
    # Avoid a large foreground dish or a page with only a sliver
    # of support. The far edge should cut into the field.
    if depth < 0.18 and across < 0.16 and count < 2:
        return []
    edge = terrain_shape.edge(g, depth)
    return [
        (
            float(meal),
            [("dining_table", edge / g.shape[::-1])],
            "exposed near surface supporting curved rims",
            {"depth": depth, "rims": int(count), "relief": float(r)},
        )
    ]


def detect(gray, image=None, *, context=None, curves=None):
    """Allow sharing the lineup context and radial peaks within one RGB pass."""
    if min(gray.shape) < 40 or np.ptp(gray) < 25:
        return []
    if image is None:
        image = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    meal, shape, bound, desk = lineup_shape.parameters()[-1]
    ctx = (
        lineup_shape.context(gray).astype("f").astype(float)
        if context is None
        else context
    )
    rows = setting_shape.curves(gray) if curves is None else curves
    if len(rows) < 2:
        return []
    radial = setting_shape.arcs(gray, rows).astype("f").astype(float)
    x = np.r_[ctx, radial]
    m = terrain_shape.evaluate(x, meal)
    if m < 1.75:
        return []
    d = terrain_shape.evaluate(x, desk)
    v = terrain_shape.evaluate(radial, shape)
    y = terrain_shape.evaluate(setting_shape.bands(gray, rows), bound)
    return _select(gray, image, (m, d, v), y, rows)
