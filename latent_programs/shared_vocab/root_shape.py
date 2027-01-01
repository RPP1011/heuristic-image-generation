"""Find repeated tapered roots in a fan or a compact cluster of cut vegetables.

Each proposal needs its own pair of converging edges and rounded transverse
profile. Group tests only select existing measurements.
"""

import cv2 as cv
import numpy as np


def _pairs(g):
    """Opposite edge normals with common axial extent, ordered narrow end first."""
    lsd = cv.createLineSegmentDetector(cv.LSD_REFINE_NONE)
    raw = lsd.detect(g)[0]
    if raw is None:
        return
    x, y, u, v = raw.reshape(-1, 4).T
    l = np.hypot(u - x, v - y)
    use = (l >= 11) & (l <= 78)
    x, y, u, v, l = x[use], y[use], u[use], v[use], l[use]
    if not len(l):
        return
    tx = (u - x) / l
    ty = (v - y) / l
    dot = tx[:, None] * tx + ty[:, None] * ty
    cross = tx[:, None] * ty - ty[:, None] * tx
    i, j = np.where(
        (dot < -0.947)
        & (abs(cross) > 0.035)
        & (abs(cross) < 0.305)
        & (np.triu(np.ones_like(dot), 1) > 0)
    )
    if not len(i):
        return
    xa = (x[i] + u[i] - x[j] - u[j]) * 0.5
    ya = (y[i] + v[i] - y[j] - v[j]) * 0.5
    X = tx[i] - tx[j]
    Y = ty[i] - ty[j]
    norm = np.hypot(X, Y)
    X /= norm
    Y /= norm
    width = Y * xa - X * ya
    sep = X * xa + Y * ya
    L = (l[i] + l[j]) * 0.5
    valid = (
        (abs(width) > 3)
        & (abs(width) < 0.5 * L)
        & (abs(width) < 25)
        & (abs(sep) < 0.45 * L)
        & (np.minimum(l[i], l[j]) > 0.56 * L)
    )
    if not valid.any():
        return
    i, j, X, Y, width, sep, L = [a[valid] for a in (i, j, X, Y, width, sep, L)]
    xm = (x[i] + u[i] + x[j] + u[j]) * 0.25
    ym = (y[i] + v[i] + y[j] + v[j]) * 0.25
    k = (ty[i] * X - tx[i] * Y) * -2
    sign = np.sign(k * width)
    wid = abs(width)
    ratio = abs(k) * L / wid
    r = np.stack(
        (xm, ym, X * sign, Y * sign, L, wid, ratio, width, np.abs(sep)), axis=1
    )
    return r[ratio < 1.77]


def _extract(g, a):
    x, y, X, Y, L, w, r, _v, _d = a.T[:, :, None, None]
    t = np.linspace(-0.46, 0.46, 15)[None, :, None]
    z = np.linspace(-1, 1, 17)[None, None, :]
    m = w * (1 + t * r) * z
    u = x + X * L * t - Y * m
    h = y + Y * L * t + X * m
    n = cv.remap(
        g,
        u.reshape(-1, 17).astype("f"),
        h.reshape(-1, 17).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return n.reshape(-1, 15, 17).astype("f")


def _outline(row):
    x, y, X, Y, L, w, r, *_ = row
    # Thin roots have sloping flanks beyond the two strongest gradients.
    depth = 1.05 if w / L < 0.17 else 0.79
    pts = []
    for t, z in (
        (-0.55, -0.5),
        (-0.48, -1),
        (0.48, -1),
        (0.56, -0.6),
        (0.56, 0.6),
        (0.48, 1),
        (-0.48, 1),
        (-0.55, 0.5),
    ):
        d = w * (1 + t * r * 0.76) * z * depth
        pts.append([x + X * t * L - Y * d, y + Y * t * L + X * d])
    return np.array(pts)


def _select(a, q):
    x, y, X, Y, L, w, r, v, _d = a.T
    mid = q[:, :, 6:11].mean(2)
    near = q[:, :, 1:4].mean(2)
    far = q[:, :, 13:16].mean(2)
    support = ((mid > near + 5) & (mid > far + 5)).mean(1)
    light = mid.mean(1)
    edge = light - np.maximum(near.mean(1), far.mean(1))
    profile = q.mean(1)
    crown = profile[:, 6:11].mean(1) - 0.5 * (
        profile[:, 3:6].mean(1) + profile[:, 11:14].mean(1)
    )
    ok = (
        (L / w > 3.1)
        & (L / w < 14)
        & (v < 0)
        & (L > 16)
        & (edge > 8)
        & (support > 0.56)
        & (q.std(1).mean(1) < 22)
        & (mid.std(1) < 19)
        & (crown > 0.075 * (np.ptp(profile, axis=1) + 1))
    )
    k = np.flatnonzero(ok)
    if len(k) < 4:
        return []
    x, y, X, Y, L, w, r, _v, _d = a[k].T

    def gap(x):
        return abs(x[:, None] - x[None, :])

    def ratio(x):
        return np.maximum(x[:, None], x[None, :]) / np.minimum(x[:, None], x[None, :])

    dist = np.hypot(gap(x), gap(y))
    angle = abs(X[:, None] * X + Y[:, None] * Y)
    # Neighboring roots should have similar widths and local exposure.
    close = (
        (dist < 1.85 * L[:, None])
        & (gap(light[k]) < 24)
        & (ratio(w) < 1.65)
        & (ratio(L) < 1.48)
    )
    best = []
    for t in close:
        j = k[t]
        if len(j) < 4 or len(j) <= len(best):
            continue
        if angle[t][:, t].mean() > 0.92:
            continue
        tip = np.stack([x[t] - 0.5 * X[t] * L[t], y[t] - 0.5 * Y[t] * L[t]])
        spread = np.linalg.norm(np.std(tip, axis=1)) / L[t].mean()
        regular = L[t].std() / L[t].mean()
        # A fan has converging tips, pronounced taper and strong relief.
        fan = (
            len(j) >= 5
            and spread < 0.45
            and np.mean(r[t]) > 0.55
            and np.ptp(profile[j], axis=1).mean() > 68
        )
        # Cut roots have broad, smooth surfaces and similar cut lengths.
        cut = (
            regular < 0.1
            and np.mean(w[t] / L[t]) > 0.22
            and np.min(w[t] / L[t]) > 0.19
            and mid[j].std(1).mean() < 7
            and light[j].std() < 6
            and spread < 1.1
        )
        if fan or cut:
            best = j
    return best


def _assemble(gray, a, q):
    for j in _select(a, q):
        # Two bright ridges with a deep channel may span two touching
        # carrots. Do not report that pair as an individual silhouette.
        center = q[j, :, 5:12].mean(0)
        valley = (
            np.minimum(
                np.maximum.accumulate(center), np.maximum.accumulate(center[::-1])[::-1]
            )
            - center
        )
        # Flat painted wedges have contrasting sides but no interior relief.
        if valley.max() > 4 or np.ptp(center[1:-1]) < 3:
            continue
        poly = np.clip(_outline(a[j]), 0, np.array(gray.shape[::-1]) - 1)
        yield 0.8, [("carrot", poly)]


def propose(gray):
    """Yield separately editable root polygons in unpadded input pixels."""
    a = _pairs(gray)
    if a is not None and len(a) >= 4:
        yield from _assemble(gray, a, _extract(gray, a))
