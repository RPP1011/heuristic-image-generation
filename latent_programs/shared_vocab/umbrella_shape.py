"""Detect groups of open parasols viewed from the side.

Demand independent evidence for the arched top, lower lip, taper at
both ends and a narrow vertical support. Repeated shapes alone are
ambiguous (e.g. parking meters). Look for an unobstructed expanse above
at least one of the pair. Only the fabric is localized.
"""

from functools import lru_cache

import cv2 as cv
import numpy as np


def _coords(dip, tilt, width):
    """A shallow arch with a small cusp at its hub, and its tangent slope."""
    t = np.linspace(-0.5, 0.5, 51)
    xi = t * width
    yi = dip * width * (3 * t * t + 0.5 * abs(t) - 1)
    grad = dip * (6 * t + np.sign(t) * 0.5)
    a = np.arctan(tilt)
    c = np.cos(a)
    s = np.sin(a)
    return xi * c - yi * s, yi * c + xi * s, (c * grad + s) / (c - s * grad)


@lru_cache(None)
def _kernels(dip, tilt, width):
    """Distribute unit normals along the arch and lower chord by bilinear weights."""
    x, y, d = _coords(dip, tilt, width)
    x2 = np.linspace(-0.49, 0.49, 51) * width / (1 + tilt**2) ** 0.5
    y2 = x2 * tilt
    x0 = round(min(min(x), min(x2)) - 0.6)
    y0 = round(min(min(y), min(y2)) - 0.6)
    x1 = round(max(max(x), max(x2)) + 0.6)
    y1 = round(max(max(y), max(y2)) + 0.6)
    weights = np.zeros((y1 - y0 + 1, x1 - x0 + 1, 4), "f")
    for q, r, m, i in [(x, y, d, 0), (x2, y2, np.full(len(x2), tilt), 2)]:
        a = np.arctan(m)
        for z, w in [(0, -np.sin(a)), (1, np.cos(a))]:
            for j in range(2):
                for k in range(2):
                    b = np.floor(q) + j
                    e = np.floor(r) + k
                    np.add.at(
                        weights[:, :, z + i],
                        (e.astype(int) - y0, b.astype(int) - x0),
                        w * (1 - abs(q - b)) * (1 - abs(r - e)) / len(q),
                    )
    return weights, x0, y0


def _grad(g):
    x = cv.Sobel(g, cv.CV_32F, 1, 0, ksize=3, scale=0.25)
    y = cv.Sobel(g, cv.CV_32F, 0, 1, ksize=3, scale=0.25)
    den = np.sqrt(cv.blur(x * x + y * y, (5, 5)) + 120)
    return x / den, y / den


def _scan(g):
    """Return score, rim midpoint, rise/span, slope, span and signed edge responses."""
    wt = 18
    for width in (27, 39, 56, 81, 115):
        if width > g.shape[1] or 0.25 * width > g.shape[0]:
            continue
        size = wt / width
        im = cv.resize(
            g,
            None,
            fx=size,
            fy=size,
            interpolation=cv.INTER_AREA,
        )
        gx, gy = _grad(im)
        field = np.stack([gx, gy], axis=2)
        for dip in (0.19, 0.30):
            slope = 0.0
            k, x0, y0 = _kernels(dip, slope, wt)
            if k.shape[0] > len(im) or k.shape[1] > im.shape[1]:
                continue
            top = cv.matchTemplate(field, k[:, :, :2], cv.TM_CCORR)
            bottom = cv.matchTemplate(field, k[:, :, 2:], cv.TM_CCORR)
            score = abs(top - 0.43 * bottom)
            peak = (cv.dilate(score, np.ones((5, 5), "u1")) == score) & (score > 1.15)
            y, x = np.where(peak)
            xmid = x - x0
            ymid = y - y0
            ok = (
                (xmid >= 8)
                & (xmid < im.shape[1] - 8)
                & (ymid >= dip * wt + 1)
                & (ymid <= len(im) - 2)
            )
            for xx, yy, v, b, s in zip(
                xmid[ok],
                ymid[ok],
                top[y[ok], x[ok]],
                bottom[y[ok], x[ok]],
                score[y[ok], x[ok]],
            ):
                if abs(v) < 0.87:
                    continue
                yield (
                    s,
                    (xx + 0.5) / size,
                    (yy + 0.5) / size,
                    dip,
                    slope,
                    width,
                    v,
                    b,
                )


def _patches(g, a):
    # Standardize the width to 48 pixels and the rim midpoint to (34, 18).
    x = np.arange(-34, 35, dtype="f") / 48
    y = np.arange(-18, 31, dtype="f") / 48
    xs = a[:, 1, None, None] + x[None, None, :] * a[:, 5, None, None] - 0.5
    ys = a[:, 2, None, None] + y[None, :, None] * a[:, 5, None, None] - 0.5
    xs, ys = np.broadcast_arrays(xs, ys)
    pts = np.stack([xs, ys], axis=3).reshape(-1, len(x), 2).astype("f")
    return cv.remap(
        g, pts, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).reshape(len(a), len(y), len(x))


def _supported(a, mm):
    n = len(a)
    # The arch and the chord must bound the same side of a contrast change.
    sign = np.sign(a[:, 6])[:, None]
    m = mm.astype("f") * sign[:, :, None]
    t = np.arange(-20, 21) / 48
    yt = np.rint(18 + a[:, 3, None] * 48 * (3 * t * t + 0.5 * abs(t) - 1)).astype(int)
    img = np.arange(n)[:, None]
    x = np.arange(14, 55)
    cap = m[img, yt + 2, x]
    ext = m[img, yt - 2, x]
    lip = m[:, 16, x]
    below = m[:, 20, x]
    top = cap - ext
    bot = lip - below
    mid = m[img, (yt + 18) // 2, x]
    depth = mid - np.maximum(ext, below)
    noise = m[:, 12:21, :].std(axis=(1, 2)) + 12
    # Look just below the middle of the rim for a sustained narrow ridge or valley.
    stem = []
    for w in (2, 4):
        c = m[:, 20:38, 31:38]
        left = m[:, 20:38, 31 - w : 38 - w]
        right = m[:, 20:38, 31 + w : 38 + w]
        high = np.minimum(c - left, c - right)
        low = np.minimum(left - c, right - c)
        stem.append(
            np.maximum(
                np.maximum(
                    np.clip(high / 20, -1, 1).mean(axis=1),
                    np.clip(low / 20, -1, 1).mean(axis=1),
                ).max(axis=1),
                0,
            )
        )
    pole = np.maximum(*stem)
    # Both tips must stand clear of the background.
    outside = np.maximum(
        m[:, 14:19, 4:10].mean(axis=(1, 2)), m[:, 14:19, 59:65].mean(axis=(1, 2))
    )
    clearance = (mid.mean(axis=1) - outside) / noise

    return (
        ((top > 11).mean(axis=1) > 0.75)
        & ((bot > 11).mean(axis=1) > 0.64)
        & ((depth > 11).mean(axis=1) > 0.66)
        & (clearance > 0.8)
        & (depth.mean(axis=1) / noise > 0.3)
        & (pole > 0.3)
    )


def _groups(g, a):
    if len(a) < 2:
        return
    m = _patches(g, a)
    keep = np.flatnonzero(_supported(a, m))
    accepted = set()
    for i in keep:
        for j in keep:
            if a[i, 1] >= a[j, 1] or a[i, 6] * a[j, 6] < 0:
                continue
            w = 0.5 * (a[i, 5] + a[j, 5])
            if (
                not 0.85 * w < a[j, 1] - a[i, 1] < 3 * w
                or abs(a[j, 2] - a[i, 2]) > 0.38 * w
            ):
                continue
            if max(a[i, 5], a[j, 5]) > 1.6 * min(a[i, 5], a[j, 5]):
                continue
            if min(m[i, :4].std(), m[j, :4].std()) > 9:
                continue
            accepted.update((i, j))
    seen = []
    for i in sorted(accepted, key=lambda i: -a[i, 0]):
        s, x, y, dip, slope, width, _, _ = a[i]
        if any(abs(x - u) < 0.3 * width and abs(y - v) < 0.3 * width for u, v in seen):
            continue
        seen.append((x, y))
        xx, yy, _ = _coords(dip, slope, width)
        q = np.stack([x + xx[::5], y + yy[::5]], axis=1)
        q = np.clip(q, 0.5, np.asarray(g.shape[::-1]) - 0.5)
        yield float(min(0.96, 0.72 + 0.1 * s)), [("umbrella", q)]


def propose(gray):
    """Return only canopies corroborated by neighboring supported arches."""
    if gray.shape[1] < 2 * 27 or gray.shape[0] < 16:
        return
    yield from _groups(gray, np.asarray(list(_scan(gray))))
