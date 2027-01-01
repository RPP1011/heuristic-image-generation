"""Follow adjacent ridges of hanging banana bunches without hue evidence.

Look for a fan in which three lobes diverge from a shared narrow end.
Unlike a closed contour search, this can separate fruit touching all along
a flank. Each must show its own sustained ridge and side valleys.
"""

import cv2 as cv
import numpy as np

_T = np.arange(-9, 10, dtype="f") * 0.22
_X = np.arange(-8, 9, dtype="f") * 0.125


def _seeds(gray):
    """Three nearby transverse peaks separated by two valleys."""
    rows = []
    for blur, mn, mx in [(1, 3, 7), (2, 6, 13), (3, 11, 24)]:
        a = cv.GaussianBlur(gray, (0, 0), blur)
        d = np.diff(a.astype("i2"), axis=1)
        y, x = np.nonzero((d[:, :-1] > 0) & (d[:, 1:] <= 0))
        x = x + 1
        left = x[1:-1] - x[:-2]
        right = x[2:] - x[1:-1]
        w = (left + right) * 0.5
        j = (
            (y[:-2] == y[2:])
            & (np.minimum(left, right) >= mn)
            & (np.maximum(left, right) <= mx)
            & (abs(left - right) < w * 0.5)
            & (y[1:-1] > w)
            & (y[1:-1] < len(gray) - w)
            & (w >= 6)
        )
        if not j.any():
            continue
        x0, x1, x2, y0, w = x[:-2][j], x[1:-1][j], x[2:][j], y[1:-1][j], w[j]
        m = a[y0, x1].astype("f")
        l = a[y0, x0]
        r = a[y0, x2]
        dl = a[y0, (x0 + x1) // 2]
        dr = a[y0, (x1 + x2) // 2]
        depth = np.minimum(np.minimum(m, l) - dl, np.minimum(m, r) - dr)
        k = (depth >= 6) & (abs(m - l) < 50) & (abs(m - r) < 50)
        if k.any():
            rows.append(np.c_[x0, x1, x2, y0, w][k])
    if rows:
        return np.vstack(rows).astype("f")


def _read(gray, a, t, x, offset=0, slope=0):
    w = a[:, 4:5, None, None]
    u = a[:, :3, None, None] + w * (offset + slope * t[:, None] + x)
    v = a[:, 3:4, None, None] + t[:, None] * w
    z = np.stack(np.broadcast_arrays(u, v), axis=-1).astype("f")
    return (
        cv.remap(
            gray,
            z.reshape(-1, len(t) * len(x), 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(z.shape[:-1])
        .astype("f")
    )


def _axes(gray, a):
    """Refine each peak over successive cross sections and fit the three axes."""
    q = _read(gray, a, _T[4:-4], _X)
    center = (q[:, :, :, 3:-5] + q[:, :, :, 4:-4] * 2 + q[:, :, :, 5:-3]) * 0.25
    l = q[:, :, :, :-8]
    r = q[:, :, :, 8:]
    depth = center - np.maximum(l, r)
    edge = center - 0.5 * (l + r)
    loc = _X[4:-4]
    quality = np.minimum(depth, 25) + np.minimum(edge, 40) * 0.35 - abs(loc) * 24
    k = quality.argmax(3)

    def at(z):
        return np.take_along_axis(z, k[:, :, :, None], axis=3)[:, :, :, 0]

    mid = at(center)
    ok = (at(depth) > 4) & (at(edge) > 10)

    def avg(z):
        return (z * ok).sum(2) / np.maximum(1, ok.sum(2))

    t = _T[4:-4]
    slope = avg(loc[k] * t) / np.maximum(0.001, avg(t * t))
    offset = avg(loc[k] - t * slope[:, :, None])
    err = avg(abs(loc[k] - offset[:, :, None] - t * slope[:, :, None]))
    sep = slope[:, 2] - slope[:, 0]
    rate = ok.mean(2)
    mu = mid.mean(2)
    # Avoid ruler-straight bars, disjoint peaks and converging crossings.
    supported = (
        (rate.min(1) > 0.88)
        & (err.max(1) < 0.16)
        & (err.mean(1) < 0.095)
        & (err.min(1) > 0.012)
        & (sep > 0.22)
        & (sep < 0.48)
        & (abs(slope[:, 1] - 0.5 * (slope[:, 0] + slope[:, 2])) < 0.17)
        & (mu.std(1) < 16)
        & (mid.std(2).max(1) < 25)
    )
    if supported.any():
        strength = rate.mean(1) - err.mean(1)
        return a[supported], offset[supported], slope[supported], strength[supported]


def _tips(gray, a, offset, slope):
    """Reread along the fitted axes, checking rounded rims and distal separation."""
    q = _read(
        gray,
        a,
        np.arange(-12, 13, dtype="f") * 0.2,
        np.arange(-5, 6, dtype="f") * 0.125,
        offset[:, :, None, None],
        slope[:, :, None, None],
    )
    core = q[:, :, :, 4:7].mean(3)
    l = q[:, :, :, :3].mean(3)
    r = q[:, :, :, -3:].mean(3)
    rise = core - 0.5 * (l + r)
    mid = core[:, :, 8:17]
    near = core[:, :, :5].mean((1, 2))
    far = core[:, :, 20:].mean((1, 2))
    body = mid.mean((1, 2))
    # A ridge should strengthen beyond the shared stem. The far flanks
    # should still be resolved at least two widths down the bunch.
    tips = rise[:, :, 20:24].mean(2)
    early = rise[:, :, 2:6].mean((1, 2))
    x = q[:, :, 8:17, :]
    gradient = np.diff(x, axis=3)
    mono = (gradient[:, :, :, :4] >= -3).mean((1, 2, 3)) + (
        gradient[:, :, :, -4:] <= 3
    ).mean((1, 2, 3))
    drop = rise[:, :, 8:17].mean((1, 2))
    crown = body - 0.5 * (x[:, :, :, 3] + x[:, :, :, 7]).mean((1, 2))
    noise = abs(np.diff(mid, axis=2)).mean((1, 2))
    return (
        ((tips > 6).sum(1) >= 2)
        & (tips.min(1) > -12)
        & (early < 0.45 * drop)
        & (body - near > 17)
        & (near + far > 1.2 * body)
        & (mid.mean(2).std(1) < 17)
        & (mono > 1.56)
        & (noise > 2)
        & (noise < 9)
        & (crown < 0.5 * drop)
        & (drop - crown > 8)
    )


def _outline(x, y, w, sl):
    t = np.array(
        [-2.05, -1.7, -0.65, 0.7, 1.75, 2.17, 2.35, 2.17, 1.75, 0.7, -0.65, -1.7]
    )
    width = np.array(
        [0, -0.24, -0.42, -0.51, -0.5, -0.36, 0, 0.36, 0.5, 0.51, 0.42, 0.24]
    )
    return np.stack((x + w * (width + sl * t), y + w * t), axis=1)


def propose(gray):
    """Yield independent banana outlines in unpadded 160-pixel coordinates."""
    a = _seeds(gray)
    if a is None:
        return
    axes = _axes(gray, a)
    if axes is None:
        return
    a, offset, slope, strength = axes
    valid = _tips(gray, a, offset, slope)
    used = []
    for j in np.argsort(-strength):
        if not valid[j] or strength[j] < 0.90:
            continue
        y, w = a[j, 3:5]
        for x, off, sl in zip(a[j, :3], offset[j], slope[j]):
            x = x + w * off
            if any(abs(x - X) < 0.6 * w and abs(y - Y) < 2 * w for X, Y in used):
                continue
            used.append((x, y))
            q = _outline(x, y, w, sl)
            yield float(strength[j]), [("banana", np.clip(q, 0, gray.shape[::-1]))]
