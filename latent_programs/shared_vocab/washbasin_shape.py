"""Test for a compact drain inside a supported washbasin.

Look outward from a low-contrast-surrounded dark recess. The surrounding
opening may be a smooth oval or a rounded rectangle. Its outer edge can
cross the frame, but its drain must be visible. The projected oval is an
approximation to the fixture footprint and excludes taps and plumbing.
"""

from functools import lru_cache

import cv2 as cv
import numpy as np


def _samples(g, xy):
    return cv.remap(
        g, xy.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


def _rays(n):
    t = np.arange(n) * 2 * np.pi / n
    return np.column_stack([np.cos(t), np.sin(t)])


def _drains(g):
    """Measure compact holes from the recovery of contrast along radial cuts."""
    smooth = cv.GaussianBlur(g, (3, 3), 0.58)
    contrast = cv.GaussianBlur(g, (11, 11), 2.3) - smooth
    y, x = np.where(
        (contrast == cv.dilate(contrast, np.ones((5, 5), "u1"))) & (contrast > 29)
    )
    if not len(x):
        return
    xy = np.column_stack([x, y])
    angles = _rays(16)
    offsets = angles[None, :, :] * np.array([3, 4, 5])[:, None, None]
    floor = _samples(g, (xy[:, None, None, :] + offsets).reshape(-1, 16, 2)).reshape(
        -1, 3, 16
    )
    step = floor.mean(1) - smooth[y, x, None]
    strength = step.mean(1)
    # A line or corner has weak support in at least one direction.
    ok = (
        (step.min(1) > 0.43 * strength)
        & (strength >= 60)
        & (floor.std((1, 2)) < 0.35 * strength)
    )
    ok &= np.abs(np.diff(floor, axis=2)).mean((1, 2)) < 0.13 * strength
    for index in np.flatnonzero(ok):
        center = xy[index]
        delta = _rays(24)[None] * np.arange(0, 8.5, 0.5)[:, None, None]
        profile = _samples(g, center + delta)
        radius = 0.5 * (
            (profile[:10] - g[tuple(center[::-1])]) < 0.59 * strength[index]
        ).sum(0)
        width = radius[[0, 1, 11, 12, 13, 23]].mean() * 2
        height = radius[[5, 6, 7, 17, 18, 19]].mean() * 2
        if radius.mean() < 1.075 or width < 0.79 * height or radius.std() > 0.93:
            continue
        if np.abs(np.diff(profile[10:], axis=1)).mean() >= 13:
            continue
        yield *center.astype(float), width, height


@lru_cache(maxsize=1)
def _templates():
    """Radii, foreshortening, slope and possible offsets from a drain."""
    r, h, t, a, b = np.meshgrid(
        [11, 14, 17, 20, 24, 28, 32, 38],
        [0.37, 0.5, 0.65, 0.82, 1],
        [-0.35, 0, 0.35],
        [-0.25, 0, 0.25],
        [0.05, 0.35, 0.57],
    )
    r, h, t, a, b = [q.reshape(-1, 1).astype("f") for q in (r, h, t, a, b)]
    phi = np.arange(36, dtype="f") * np.pi / 18
    dx = r * np.cos(phi)
    dy = r * h * np.sin(phi)
    co, si = np.cos(t), np.sin(t)
    return (
        r[:, 0],
        h[:, 0],
        t[:, 0],
        a[:, 0],
        b[:, 0],
        co * dx - si * dy,
        si * dx + co * dy,
    )


def _rims(g, drain):
    """Search for a continuous shared transition near the predicted rim."""
    x, y, w, height = drain
    R, H, T, A, B, DX, DY = _templates()
    rows, cols = g.shape
    ok = (R > 2.9 * w) & (R < 9.8 * w) & (R * H >= 7.3) & (R * H > 2.1 * height)
    ok &= (
        (R < 1.28 * min(x, cols - x))
        & (R * H < 1.27 * min(y, rows - y + 5))
        & (np.abs(H - height / w) < 0.49)
    )
    if not ok.any():
        return
    r, h, t = R[ok], H[ok], T[ok]
    dx, dy = DX[ok], DY[ok]
    u = x + r * A[ok]
    v = y - r * h * B[ok]

    def read(factor):
        return cv.remap(
            g,
            (u[:, None] + dx * factor).astype("f"),
            (v[:, None] + dy * factor).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    inside, base, a, b, c, d, outside = [
        read(q) for q in (0.55, 0.74, 0.87, 0.96, 1.04, 1.13, 1.23)
    ]
    jumps = np.stack([b - a, c - b, d - c])
    rise = np.clip((jumps.max(0) - 2) / 18, 0, 1)
    fall = np.clip((-jumps.min(0) - 2) / 18, 0, 1)
    edge = np.maximum(rise, fall)
    common = np.maximum(rise.mean(1), fall.mean(1))
    continuity = edge.reshape(len(r), 6, 6).mean(2).min(1)
    rough = np.minimum(abs(inside - base), 35).mean(1)
    focus = (np.maximum(abs(inside - base), abs(outside - d)) < abs(jumps).max(0)).mean(
        1
    )
    scores = (
        0.43 * common
        + 0.32 * edge.mean(1)
        + 0.14 * focus
        + 0.11 * continuity
        - 0.005 * rough
    )
    for j in scores.argsort()[::-1][:8]:
        if scores[j] < 0.51:
            break
        yield u[j], v[j], r[j], h[j], t[j]


def _axes(h, t):
    co, si = np.cos(t), np.sin(t)
    return np.array([[co, si], [-h * si, h * co]])


def _verify(g, blurred, drain, rim):
    """Reject busy interiors, flat markings and edges with changing polarity."""
    u, v, r, h, t = rim
    x, y, w, height = drain
    radii = np.arange(0.05, 1.405, 0.05)
    rays = _rays(60) @ _axes(h, t) * r
    points = rays[None] * radii[:, None, None] + [u, v]
    # Exclude the hole itself and the sector where a tap may interrupt the rim.
    floor = (radii[:, None] < 0.8) & (
        np.hypot((points[:, :, 0] - x) / w, (points[:, :, 1] - y) / height) > 1
    )
    floor &= points[:, :, 1] > v - 0.64 * r * h
    if not floor.any():
        return
    a = _samples(g, points)
    if a[floor].std() < 4 or np.mean(a[floor] > 251) > 0.5:
        return
    residual = abs(a[floor] - _samples(blurred, points)[floor])
    clutter = np.mean(residual > 6)
    delta = a[18:24] - a[15:21]
    oriented = np.clip(delta / 33, -1, 1)
    uniform = abs(oriented.mean(1)).max()
    continuity = abs(oriented.mean(0)).mean()
    support = np.mean(abs(delta).max(0) > 13)
    sign = np.sign(delta.mean(0)).mean()
    inner = a[5:13].mean(0)
    trough = np.mean((delta.max(0) > 15) & (inner - a[15:21].min(0) > 14))
    lip = np.mean(((a[14:20] - a[17:23]).max(0) > 12) & (a[15:20].max(0) > inner - 6))
    if abs(sign) < 0.65:
        return
    if h > 0.8:
        # Near-overhead views need a recessed inner wall beside the outer rim.
        if sign < 0.7 or trough < 0.65:
            return
    elif clutter > 0.08:
        return
    score = (
        0.5 * support
        + 0.3 * uniform
        + 0.2 * continuity
        + 0.15 * max(trough, lip)
        - 0.07 * residual.mean()
        - 0.5 * clutter
    )
    if score > 0.62:
        return min(1.0, float(score)), sign > 0


def propose(gray):
    """Yield a washbasin and drain in unpadded image coordinates."""
    g = gray.astype("f")
    blurred = cv.GaussianBlur(g, (5, 5), 1.0)
    found = []
    for drain in _drains(g):
        for rim in _rims(g, drain):
            match = _verify(g, blurred, drain, rim)
            if match is None:
                continue
            score, inner_rim = match
            u, v, r, h, t = rim
            x, y, w, height = drain
            # A rising edge measures the inner recess. Only that polarity
            # supports an editable basin. The lip thickness is estimated.
            radial = _rays(12) @ _axes(h, t) * r
            shell = radial * (1.32 if inner_rim else 1.08) + [u, v]
            parts = [("sink", shell)]
            if inner_rim:
                parts.append(("sink_basin", radial + [u, v]))
            hole = _rays(12) * [w / 2, height / 2] + [x, y]
            parts.append(("sink_drain", hole))
            found.append((score, parts))
    centers = []
    for score, parts in sorted(found, key=lambda r: -r[0]):
        poly = parts[0][1]
        c = poly.mean(0)
        if any(
            np.linalg.norm(c - p) < 0.35 * np.ptp(poly, axis=0).max() for p in centers
        ):
            continue
        centers.append(c)
        yield (
            score,
            [(role, np.clip(q + 0.5, 0, gray.shape[::-1])) for role, q in parts],
        )
