"""Cropped or widely spaced bicycle wheels with measurable frame rods.

Extend the same cycle_shape frame check beyond a conventional wheelbase.
The wheel search admits a truncated lower arc, then tests the visible
arc against both flanks. A separate rail test can add a cargo rack.
"""

import cv2 as cv
import numpy as np


def _banks():
    for r in (8, 10, 12, 14, 16, 18):
        pad = round(1.25 * r)
        y, x = np.mgrid[-pad : pad + 1, -pad : pad + 1]
        rho = np.hypot(x, y)
        sigma = max(0.63, 0.058 * r)
        k = np.zeros_like(rho)
        for s, weight in ((-1, 0.5), (0, -1), (1, 0.5)):
            band = np.exp(-0.5 * ((rho - r) / sigma - 2.55 * s) ** 2)
            k += weight * band / band.sum()
        yield r, pad, k.astype("f")


_BANKS = tuple(_banks())


def _centers(gray):
    """Rank annuli by contrast, footprint and evidence near ground level."""
    h, w = gray.shape
    starts = []
    for scale, g in (
        (1, gray),
        (2, cv.resize(gray, ((w + 1) // 2, (h + 1) // 2), interpolation=cv.INTER_AREA)),
    ):
        z = cv.copyMakeBorder(g.astype("f"), 0, 16, 12, 12, cv.BORDER_REPLICATE)
        for r, p, k in _BANKS:
            if min(g.shape) < 2.4 * r:
                break
            f = cv.matchTemplate(z, k, cv.TM_CCORR)
            if f.max() < 10:
                continue
            y, x = np.where((f >= 10) & (f == cv.dilate(f, np.ones((7, 7), "u1"))))
            for c, col, row in zip(f[y, x].tolist(), x.tolist(), y.tolist()):
                u, v = (col + p - 11.5) * scale, (row + p + 0.5) * scale
                if (
                    v < 0.33 * h
                    or v > h - 0.38 * scale * r
                    or u < r * 0.5 * scale
                    or u > w - r * 0.5 * scale
                ):
                    continue
                starts.append((c, u, v, r * scale))
    keep = []
    for c, x, y, r in sorted(
        starts, key=lambda q: q[0] * q[3] ** 0.45 * (0.5 + q[2] / h), reverse=True
    ):
        if any(
            (x - u) ** 2 + (y - v) ** 2 < (0.7 * min(r, s)) ** 2 for _, u, v, s in keep
        ):
            continue
        keep.append((c, x, y, r))
        if len(keep) >= 20:
            break
    return np.asarray(keep, dtype="f").reshape(-1, 4)


def _pairs(v):
    if not len(v):
        return np.empty((0, 2, 4), "f")
    _z, x, y, r = v.T
    span = x[None, :] - x[:, None]
    rise = np.abs(y[None, :] - y[:, None])
    avg = (r[None, :] + r[:, None]) * 0.5
    valid = (
        (span > 2.45 * avg)
        & (span < 5.2 * avg)
        & (rise < 0.76 * avg)
        & (np.abs(r[None, :] - r[:, None]) < 0.35 * avg)
    )
    i, j = np.where(valid)
    return np.stack([v[i], v[j]], axis=1)


def _sample(g, x, y):
    x, y = np.broadcast_arrays(x, y)
    return (
        cv.remap(
            g,
            (x - 0.5).reshape(-1, x.shape[-1]).astype("f"),
            (y - 0.5).reshape(-1, x.shape[-1]).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(x.shape)
        .astype("f")
    )


def _fit(g, pairs):
    """Check hub contrast and radial consistency only on observed arcs."""
    centers, link = np.unique(pairs.reshape(-1, 4), axis=0, return_inverse=True)
    _, x, y, r = centers.T[:, :, None, None]
    theta = np.arange(64) * np.pi / 32
    scale = np.arange(0, 1.37, 0.05)[:, None]
    px = x + r * scale * np.cos(theta)
    py = y + r * scale * np.sin(theta)
    rays = _sample(g, px, py)
    # Inspect the radial neighbourhood of each putative wheel.
    tread = rays[:, 17:24]
    rim = tread.min(1)
    inside = rays[:, 11:16].mean(1)
    outside = rays[:, 25:].mean(1)
    relief = np.minimum(inside, outside) - rim
    observed = (px[:, 22] > 0) & (px[:, 22] < g.shape[1]) & (py[:, 22] < len(g))

    def mean(a):
        return (a * observed).sum(1) / np.maximum(1, observed.sum(1))

    lower = observed.copy()
    lower[:, 32:] = False
    upper = observed.copy()
    upper[:, :32] = False
    valid = relief > 12
    lo = (valid & lower).sum(1) / np.maximum(1, lower.sum(1))
    hi = (valid & upper).sum(1) / np.maximum(1, upper.sum(1))
    contrast = mean(np.clip(relief, -24, 60))
    jitter = np.sqrt(mean((tread.argmin(1) - 3) ** 2))
    hub = inside.mean(1) - rays[:, :5].min((1, 2))
    center = inside.mean(1) - rays[:, :3].mean((1, 2))
    grain = np.abs(np.diff(rays[:, 10:15], axis=1)).mean((1, 2))
    pitch = (rays[:, 21] - rays[:, 20]).std(1)
    smooth = inside.std(1)
    measures = np.column_stack(
        [
            lo,
            hi,
            contrast,
            jitter,
            hub,
            center,
            grain,
            pitch,
            smooth,
            mean(valid),
            mean(inside - rim),
            mean(outside - rim),
        ]
    )
    return measures[link.reshape(-1, 2)]


def _supported(feats):
    lo, _hi, z, jitter, hub, center, _grain, _pitch, _smooth, support, _rel1, _rel2 = (
        feats.transpose(2, 0, 1)
    )
    return (
        (support.min(1) > 0.65)
        & (lo.min(1) > 0.55)
        & (center.max(1) > 24)
        & (hub.min(1) > 28)
        & (z.min(1) > 20)
        & (jitter.max(1) < 2.12)
    )


def _rack(gray, pair):
    # Two long, parallel horizontal rails at different heights above
    # an axle, connected at their ends by vertical uprights.
    span = pair[1, 1] - pair[0, 1]
    r = pair[:, 3].mean()
    if span < 3.6 * r:
        return None
    for direction in (-1, 1):
        _, x, y, _ = pair[int(direction > 0)]
        a, b = sorted((int(x - 2.25 * r * direction), int(x + 1.5 * r * direction)))
        if a < 3 or b > gray.shape[1] - 3:
            continue
        g = gray.astype("f")
        response = np.minimum(g[4:], g[:-4]) - g[2:-2]
        strength = (response[:, a:b] > 10).mean(1)
        levels = (y - np.arange(2, len(g) - 2)) / r
        top = np.argmax(strength * ((levels > 3.0) & (levels < 6.5)))
        low = np.argmax(strength * ((levels > 0.85) & (levels < 2.2)))
        if min(strength[top], strength[low]) < 0.5 or top + 2 * r > low:
            continue
        patch = g[top + 2 : low + 2]
        edge = np.abs(patch[:, 3:] - patch[:, :-3])
        hits = (edge > 16).mean(0)
        near = np.arange(len(hits)) + 1.5
        left = (near > a - 0.8 * r) & (near < a + 0.45 * r)
        right = (near > b - 0.45 * r) & (near < b + 0.8 * r)
        if not left.any() or not right.any():
            continue
        l = np.argmax(hits * left)
        h = np.argmax(hits * right)
        if min(hits[l], hits[h]) < 0.5:
            continue
        x0, x1 = near[l] - 1, near[h] + 1
        return np.asarray([[x0, top], [x1, top], [x1, low + 4], [x0, low + 4]], float)


def detect(gray, image=None):
    """Return the strongest linked pair in normalized image coordinates."""
    from .cycle_shape import _frame, _parts

    pairs = _pairs(_centers(gray))
    if not len(pairs):
        return []
    f = _fit(gray, pairs)
    best = None
    accepted = _supported(f)
    for p, stats in zip(pairs[accepted], f[accepted]):
        _lo, _hi, z, _jitter, _hub, center, grain, _pitch, _smooth, support, _rel1, _rel2 = (
            stats.T
        )
        if (
            center.min() < -8
            or grain.max() > 16
            or z.min() < 24
            or support.min() < 0.72
        ):
            continue
        axle = p[:, 1:] - [0.5, 0.5, 0]
        frame = _frame(gray, axle)
        if frame is None:
            continue
        score, tops = frame
        parts = _parts(gray, axle, tops)
        rack = _rack(gray, p)
        if rack is not None:
            parts.insert(1, ("cargo_rack", rack))
        fit = float(0.6 * support.mean() + 0.4 * score)
        if best is None or fit > best[0]:
            best = (
                fit,
                [(name, np.clip(q / gray.shape[::-1], 0, 1)) for name, q in parts],
                "paired rims and converging frame rods",
                {"method": "grayscale rules", "paired_rails": rack is not None},
            )
    return [best] if best else []
