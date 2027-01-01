"""Two sources of geometry for knives in an unpadded grayscale photograph.

For a hanging row or a block, trace each upright silhouette separately.
For a knife resting flat, three rivets define a candidate grip axis and
scale. Accept it only where an aligned blade continues beyond the grip.
"""

import cv2 as cv
import numpy as np


def _stems(g):
    # A local closing catches a narrow silhouette even against a shaded backing.
    for width, limit in ((9, 28), (11, 48), (7, 16)):
        ink = cv.morphologyEx(g, cv.MORPH_BLACKHAT, np.ones((1, width), "u1"))
        for contour in cv.findContours(
            (ink > limit).astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0]:
            x, y, w, h = cv.boundingRect(contour)
            if (
                h < 13
                or w < 2
                or w > 0.55 * h
                or w > 13
                or h > 77
                or y < 1
                or y + h >= g.shape[0]
            ):
                continue
            area = cv.contourArea(contour)
            if not 0.015 * h * h < area < 0.33 * h * h or area < 0.25 * w * h:
                continue
            q = np.zeros((h, w), "u1")
            cv.drawContours(q, [contour], 0, 1, -1, offset=(-x, -y))
            a = q.argmax(1) + x
            b = w - q[:, ::-1].argmax(1) + x
            ww = b - a
            p = (a + b) / 2
            center = p.mean()
            slope = (p[-h // 4 :].mean() - p[: h // 4].mean()) / (0.75 * h)
            delta = abs(p - center - slope * (np.arange(h) - h / 2))
            if (
                delta.mean() > 0.95
                or abs(slope) > 0.20
                or ww.mean() < 1.35
                or ww.mean() > 7
            ):
                continue
            yield [
                center,
                y,
                h,
                slope,
                ww.mean(),
                delta.mean(),
                ww[: h // 3].mean(),
                ww[-h // 3 :].mean(),
            ]


def _sets(rows):
    if len(rows) < 3:
        return
    c = np.asarray(rows)
    x, y, h, sl, w, *_ = c.T
    for r in rows:
        xx, yy, hh, slope, width, *_ = r
        keep = (
            (abs(y - yy) < 0.24 * hh)
            & (abs(y + h - yy - hh) < 0.25 * hh)
            & (abs(sl - slope) < 0.18)
            & (abs(x - xx) < 1.4 * hh)
            & (abs(w - width) < 0.8 * width)
        )
        indices = np.where(keep)[0]
        if len(indices) < 3:
            continue
        out = []
        for j in sorted(indices, key=lambda j: -h[j]):
            if all(abs(x[j] - x[k]) > 0.60 * (w[k] + w[j]) for k in out):
                out.append(j)
        if len(out) < 3:
            continue
        yield c[sorted(out, key=lambda j: x[j])]


def _rivets(g):
    # Look for small glints entirely enclosed by a darker surround.
    peaks = cv.dilate(g, np.ones((5, 5), "u1"))
    y, x = np.nonzero((g == peaks) & (g > 70))
    ok = (x >= 2) & (x < g.shape[1] - 2) & (y >= 2) & (y < g.shape[0] - 2)
    x = x[ok]
    y = y[ok]
    d = np.array([2, 2, 0, -2, -2, -2, 0, 2])
    circle = g[y[:, None] + np.roll(d, 2), x[:, None] + d].astype("f")
    high = g[y, x].astype("f")
    keep = (high - circle.mean(1) > 47) & ((circle + 32 < high[:, None]).sum(1) >= 6)
    return np.stack([x[keep], y[keep]], 1).astype("f")


def _triples(g):
    dots = _rivets(g)
    if len(dots) < 3 or len(dots) > 240:
        return
    dx = dots[None] - dots[:, None]
    l = (dx**2).sum(2)
    i, j = np.nonzero((l >= 45) & (l < 22**2))
    if len(i) == 0:
        return
    # Enumerate pairs of neighbours around each dot, without constructing
    # a full pair-of-pairs matrix.
    counts = np.bincount(i)
    which = np.arange(len(i))
    a = np.repeat(which, counts[i])
    b = (
        counts.cumsum()[i[a]]
        - counts[i[a]]
        + np.arange(len(a))
        - np.repeat(counts[i].cumsum() - counts[i], counts[i])
    )
    valid = (j[b] > j[a]) & (
        abs(l[i[a], j[a]] - l[i[b], j[b]])
        < 0.44 * np.maximum(l[i[a], j[a]], l[i[b], j[b]])
    )
    a, b = a[valid], b[valid]
    q = (dots[j[b]] - dots[j[a]]) * 0.5
    v = (dots[j[b]] + dots[j[a]]) * 0.5
    e = dots[i[a]] - v
    w = np.linalg.norm(q, axis=1)
    idx = np.flatnonzero(
        (np.linalg.norm(e, axis=1) < 0.14 * w)
        & (abs(e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0]) < 0.78 * w)
    )
    if not len(idx):
        return
    z = v[idx]
    q = q[idx]
    v = np.stack([-q[:, 1], q[:, 0]], axis=1)

    def read(t, u):
        p = (
            z[:, None, :]
            + q[:, None, :] * np.asarray(t)[..., None]
            + v[:, None, :] * np.asarray(u)[..., None]
        )
        return cv.remap(
            g, p.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        ).astype("f")

    t = np.array([-0.74, -0.60, -0.46, -0.27, 0.27, 0.45, 0.60, 0.74])
    core = read(t, 0)
    left = read(t, -0.75)
    right = read(t, 0.75)
    bright = read([-1.0, 1.0], 0)
    gap = core.mean(1)
    score = np.minimum(left.mean(1), right.mean(1)) - gap
    keep = (score > 26) & (core.std(1) < 22) & (bright.mean(1) > gap + 42)
    for p, d, k in zip(z[keep], q[keep], score[keep]):
        yield [*p, *d, k]


def _rack(g, c):
    x, y, h, s, w, _k, u, v = c.T
    if (
        h.mean() < 23
        or np.mean(h / w) < 6.5
        or np.ptp(s) > 0.16
        or np.ptp(y) > 0.20 * h.mean()
        or np.ptp(y + h) > 0.25 * h.mean()
    ):
        return
    # A regular grill lacks the length variation and taper of a knife row.
    if np.diff(x).std() < 0.16 * np.diff(x).mean() or (
        len(x) < 4 and (u - v).mean() < 0.45
    ):
        return
    t = np.linspace(0.05, 0.95, 21)
    xx = x[:, None] - 0.5 + (t - 0.5) * h[:, None] * s[:, None]
    yy = y[:, None] + t * h[:, None]

    def read(x, y):
        return cv.remap(
            g,
            np.stack([x, y], -1).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")

    mid = read(xx, yy)
    sides = np.minimum(
        read(xx - 0.88 * w[:, None], yy), read(xx + 0.88 * w[:, None], yy)
    )
    tops = read(xx[:, :1], y[:, None] - 1.8).ravel()
    bottoms = read(xx[:, -1:], (y + h)[:, None] + 2).ravel()
    contrast = sides - mid
    support = (contrast > 19).mean()
    if (
        support < 0.80
        or contrast.mean() < 43
        or (tops - mid.mean(1)).min() < 15
        or (bottoms - mid.mean(1)).mean() < 28
        or mid.std(1).mean() > 24
    ):
        return
    return float(support), c


def _vertical(g, row):
    x, y, h, s, w, _k, u, v = row
    t = np.linspace(0.0, 1, 6)
    yy = y + h * t
    xx = x + (t - 0.5) * h * s
    offsets = np.arange(-6, 7, dtype="f")
    p = cv.remap(
        g,
        (xx[:, None] + offsets - 0.5).astype("f"),
        np.broadcast_to(np.clip(yy[:, None] + 0.25, y + 1, y + h - 2), (6, 13)).astype(
            "f"
        ),
        cv.INTER_LINEAR,
    ).astype("f")
    # Follow the valley only within the measured sides.
    core = p[:, 4:9].argmin(1) + 4
    xx = xx + 0.75 * (core - 6)
    widths = np.interp(t, [0, 0.18, 0.5, 0.8, 1], [0.7 * u, u, w, v, 0.40 * v])
    a = np.stack([xx - 0.5 * widths, yy], axis=1)
    b = np.stack([xx + 0.5 * widths, yy], axis=1)
    return np.clip(np.vstack([a, b[::-1]]), 0, g.shape[::-1])


def _edge(p, lo, hi):
    t = np.arange(23, 57)
    b = np.arange(int(lo * 10) - 4, int(hi * 10) + 5)
    slopes = np.arange(-0.1, 0.11, 0.05)
    u = 15 + b[:, None, None] + np.rint(slopes[:, None] * (t - 23)).astype(int)
    mask = np.clip(u, 2, 28)
    score = p[t + 70, mask + 2] - p[t + 70, mask - 2]
    best = np.abs(np.clip(score, -52, 52).mean(2))
    a, j = np.unravel_index(best.argmax(), best.shape)
    return best[a, j], b[a], slopes[j], np.std(p[94:121, 13:18])


def _flat(g, row):
    x, y, a, b, signal = row
    if signal < 60:
        return
    t = np.linspace(-7, 7, 141)
    u = np.linspace(-1.5, 1.5, 31)
    xx = x + t[:, None] * a - b * u
    yy = y + t[:, None] * b + a * u
    p = cv.remap(
        g,
        xx.astype("f"),
        yy.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    neck = p[60:81]
    mean = neck.mean(0)
    center = mean[7:24].argmin() + 7
    gap = mean[center]
    if (
        neck[:, center].std() > 16
        or min(mean[: center - 1].max(), mean[center + 2 :].max()) - gap < 45
    ):
        return
    strength = neck[:, [7, 23]].min(1) - neck[:, center - 1 : center + 2].mean(1)
    if (strength > 25).mean() < 0.78 or neck[:, :6].std() + neck[:, -6:].std() > 50:
        return
    if (
        min(
            p[51:55, center - 1 : center + 2].mean(),
            p[86:90, center - 1 : center + 2].mean(),
        )
        < gap + 8
    ):
        return
    # Measure where the grip meets its surroundings on each flank.
    lo = (np.flatnonzero(mean[:center] > gap + 41)[-1] + 0.5 - 15) / 10
    hi = (np.flatnonzero(mean[center:] > gap + 41)[0] + center - 0.5 - 15) / 10
    if not 0.35 < hi - lo < 1.22:
        return
    for sign in (1, -1):
        if (
            not 0 < x + sign * 6 * a < g.shape[1]
            or not 0 < y + sign * 6 * b < g.shape[0]
        ):
            continue
        edge, d, slope, std = _edge(p[::sign], lo, hi)
        if edge < 32 or std > 14:
            continue

        # Extrude the tang to the supported working edge. Width and
        # taper come from its distance to the spine along the axis.
        def pts(t, u, sign=sign):
            t = np.asarray(t) * sign
            u = np.asarray(u)
            q = np.column_stack([x + a * t - b * u, y + b * t + a * u])
            return np.clip(q + 0.5, 0, g.shape[::-1])

        grip = pts(
            [-1.8, -1.6, 1.7, 1.7, -1.6, -1.8], [lo + 0.15, lo, lo, hi, hi, hi - 0.15]
        )
        side = 1 if d >= 0 else -1
        far = d / 10
        near = lo if side == 1 else hi
        if abs(near - far) < 0.42:
            continue
        tip = far + 3.7 * slope
        blade = pts(
            [1.65, 2.3, 5.3, 6.7, 5.3, 2.3, 1.65],
            [far, far, far + 3 * slope, (tip + near) / 2, near * 0.85, near, near],
        )
        return float(edge / 52), [("knife", blade), ("utensil_handle", grip)]


def propose(gray):
    """Yield (score, [(role, polygon), ...]) at 160 pixels on the longer side.

    An upright knife consists of its visible silhouette. For a flat knife,
    the blade is the root and the handle is a separate editable child.
    Blade reach is estimated from rivet pitch after a sustained edge fit.
    """
    if min(gray.shape) < 15:
        return
    seen = []
    fits = []
    for c in _sets(list(_stems(gray))):
        out = _rack(gray, c)
        if out:
            fits.append(out)
    for score, c in sorted(fits, key=lambda v: -len(v[1])):
        for row in c:
            x, y, h, _s, w, *_ = row
            if any(abs(x - i) < w and abs(y - j) < 0.5 * h for i, j in seen):
                continue
            seen.append((x, y))
            yield score, [("knife", _vertical(gray, row))]
    markers = list(_triples(gray))
    if len(markers) > 10:
        return
    for row in markers:
        fit = _flat(gray, row)
        if fit:
            yield fit
