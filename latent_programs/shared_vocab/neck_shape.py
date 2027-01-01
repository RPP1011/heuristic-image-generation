"""Locate paired bottles with upright necks, aligned feet and paper bands.

The 160-pixel, unpadded grayscale frame admits two complementary searches.
Small enclosed labels can survive crowded or partially occluded shoulders.
Larger exposed shoulders can locate pairs whose labels are heavily printed.
No fit is copied to a neighbor. Both locations must have their own support.
"""

import cv2 as cv
import numpy as np

from . import bottle_row_shape


def _bands(g):
    """Find upright, approximately rectangular regions over a range of thresholds."""
    h, w = g.shape
    out = []
    for threshold in (55, 90, 125, 160, 195):
        _, _, s, _ = cv.connectedComponentsWithStats((g >= threshold).astype("u1"))
        _x, y, d, e, a = s.T
        keep = (
            (d >= 3)
            & (d <= 0.24 * w)
            & (e >= 4)
            & (y > e * 0.65)
            & (y + 1.2 * e < h)
            & (e > 0.47 * d)
            & (e < 3.2 * d)
            & (a > 0.64 * d * e)
        )
        if keep.any():
            out.append(s[keep, :4])
    if not out:
        return np.empty((0, 4), "f")
    return np.vstack(out).astype("f")


def _sample(g, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        g, x.astype("f"), y.astype("f"), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")


def _detect(g, rows):
    """Require a lateral boundary and darker glass above and below the label."""
    x, y, d, e = rows.T
    xc = x + d / 2 - 0.5
    w = np.maximum(d, e * 0.8)
    central = np.arange(-2, 3) * 0.145 * d[:, None] + xc[:, None]
    label = _sample(
        g,
        np.tile(central, (1, 5)),
        (y[:, None] - 0.5 + np.linspace(0.15, 0.85, 5) * e[:, None]).repeat(5, axis=1),
    ).reshape(len(x), 5, 5)
    strength = label.mean((1, 2))
    upper = _sample(g, central, (y - 0.5 - 0.22 * w)[:, None])
    lower = _sample(g, central, (y + e - 0.5 + 0.2 * w)[:, None])
    up2 = _sample(g, central, (y - 0.5 - 0.10 * w)[:, None])
    lo2 = _sample(g, central, (y + e - 0.5 + 0.10 * w)[:, None])
    top = strength - upper.mean(1)
    bottom = strength - lower.mean(1)
    side = _sample(
        g,
        xc[:, None] + np.array([-0.60, 0.60]) * d[:, None],
        (y + e * 0.5 - 0.5)[:, None],
    )
    rel = strength - side.mean(1)
    diff = abs(upper.mean(1) - lower.mean(1))
    keep = (
        (np.minimum(top, bottom) > 39)
        & (np.maximum(upper, lower).max(1) < strength - 20)
        & (strength - np.maximum(up2, lo2).mean(1) > 18)
        & (rel > 12)
        & (diff < 55)
    )
    return rows[keep]


def _measure(g, rows):
    """Measure cap, throat and foot as offsets from the two edges of the label."""
    x, y, d, e = rows.T
    w = np.maximum(d * 1.20, e * 0.90)
    xc = x + (d - 1) / 2

    def read(offsets, base):
        u = xc[:, None, None] + np.arange(-8, 9)[None, None, :] * 0.1 * w[:, None, None]
        v = base[:, None, None] - 0.5 + offsets[None, :, None] * w[:, None, None] * 0.1
        u, v = np.broadcast_arrays(u, v)
        return _sample(g, u.reshape(len(x), -1), v.reshape(len(x), -1)).reshape(u.shape)

    # Vertical measurements in this branch are tenths of the fitted width.
    upper = read(-np.arange(1, 34), y)
    lower = read(np.arange(1, 13), y + e)
    core = upper[:, :, 7:10].mean(2)

    strips = np.stack([upper[:, :, 3:6].mean(2), upper[:, :, 11:14].mean(2)], 2)
    lo = lower[:, :, 6:11].mean(2)
    foot_rise = lo[:, 4:] - lo[:, :-4]
    foot = foot_rise.argmax(1) + 2
    fd = foot_rise.max(1)
    sides = strips - core[:, :, None]

    roll = np.cumsum(np.clip(sides, -40, 100), axis=1)
    score = (roll[:, 7:24] - roll[:, 2:19]) / 5
    center = score.min(2).argmax(1) + 5
    edge = score.min(2).max(1)
    ii = np.arange(len(x))
    end = center[:, None] + np.arange(3, 11)
    jump = core[ii[:, None], end] - core[ii[:, None], end - 3]
    cap = end[ii, jump.argmax(1)] - 1
    drop = jump.max(1)

    glass = abs(lo[:, :2].mean(1) - core[:, :3].mean(1))
    low = lower[:, :2, 5:12].mean((1, 2))
    uniform = upper[:, :3, 5:12].std((1, 2))
    label = _sample(
        g, xc[:, None], y[:, None] + np.arange(2, 9) * e[:, None] / 10
    ).mean(1)
    band = label - low
    return np.column_stack(
        [rows, w, cap, center, foot, fd, edge, drop, glass, uniform, band]
    )


def _together(a):
    """Compare band centers and dimensions before assigning a shared baseline."""
    x, y, d, e, w, *_ = a.T
    dx = x + d / 2
    dy = y + e / 2
    dist = dx[:, None] - dx
    s = (w[:, None] + w) / 2
    m = (
        (dist > 0.75 * s)
        & (dist < 1.85 * s)
        & (abs(w[:, None] - w) < 0.40 * s)
        & (abs(e[:, None] - e) < 0.42 * s)
        & (abs(dy[:, None] - dy) < 0.36 * s)
    )
    i, j = np.where(m)
    return np.stack([a[j], a[i]], 1)


def _kernel(half):
    """A dark tube broadens through a shoulder over about 40% of the diameter."""
    size = 2 * half + 1
    y, x = np.mgrid[-round(0.8 * size) : round(0.65 * size) + 1, -half : half + 1]
    width = (0.19 + 0.28 * np.clip(y / (0.39 * size), 0, 1)) * size
    mask = np.clip(width - abs(x) + 0.5, 0, 1).astype("f")
    return cv.GaussianBlur(mask, (3, 3), 0.50), round(0.8 * size)


_KERNELS = [(half, *_kernel(half)) for half in [4, 5, 7, 9, 12, 16]]


def _starts(g, low=0.71):
    """Match only the shoulder and neck. The cap and base are checked later."""
    g = g.astype("f")
    out = []
    for r, kernel, v in _KERNELS:
        if kernel.shape[0] >= len(g) or kernel.shape[1] >= g.shape[1]:
            continue
        scores = -cv.matchTemplate(g, kernel, cv.TM_CCOEFF_NORMED)
        ys, xs = np.where((scores >= low) & (scores >= cv.dilate(scores, None)))
        if len(xs):
            out.append(
                np.stack(
                    [xs + r, ys + v, np.full(len(xs), 2 * r + 1), scores[ys, xs]], 1
                ).astype("f")
            )
    return np.vstack(out) if out else np.empty((0, 4), "f")


def _parts(g, seeds):
    """Sample around each shoulder and test the outward transition on both sides."""
    x, y, d, _c = seeds.T[:, :, None, None]
    xys = x + np.arange(-5, 6) * d * 0.12
    yy = y + np.arange(-15, 32)[:, None] * d * 0.125
    u, v = np.broadcast_arrays(xys, yy)
    arr = (
        cv.remap(
            g,
            u.reshape(len(x), -1).astype("f"),
            v.reshape(len(x), -1).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(u.shape)
        .astype("f")
    )
    n = arr[:, 10:16, :]
    top = arr[:, :10, :]
    xc = n[:, :, 4:7].mean(2)
    relative = (
        np.stack((n[:, :, 1:3].mean(2), n[:, :, 8:10].mean(2)), 2) - xc[:, :, None]
    )
    throat = relative.mean(1).min(1)
    h = top[:, :, 4:7].mean(2)
    gap = h.max(1) - xc.mean(1)
    light = xc.std(1)
    exposed = np.minimum(1, np.maximum(0, relative / 30)).mean(1).min(1)
    waist = arr[:, 19:23, 2:9]
    wh = waist.mean((1, 2))
    spread = np.stack((waist[:, :, :2].mean((1, 2)), waist[:, :, -2:].mean((1, 2))), 1)
    turn = (relative.mean(1) - spread + wh[:, None]).min(1)
    body = arr[:, 19:, 2:9].mean(2)
    shelf = arr[:, 19:, 1:10].std(2)
    edge = body[:, 10:] - body[:, 6:-4]
    q = 0.8 * edge - 0.35 * shelf[:, 10:]
    # Offsets here are eighths of the nominal body width.
    est = 12 + q.argmax(1)
    foot = q.max(1)
    dark = body[:, :6].mean(1)
    step = dark - xc.mean(1)
    rough = waist.std(2).mean(1)

    return np.column_stack(
        (seeds, throat, gap, light, exposed, turn, foot, step, rough, est)
    )


def _duos(arr):
    """Require compatible diameter, spacing and shoulder height."""
    x, y, w, _c, th, _top, _light, env, turn, _foot, _step, _rough, _est = arr.T
    valid = (th > 12) & (env > 0.5) & (turn > 8)
    ix = np.flatnonzero(valid)
    if len(ix) < 2:
        return
    x, y, d = x[ix], y[ix], w[ix]
    a = (d[:, None] + d) / 2
    dx = (x[:, None] - x) / a
    dy = abs(y[:, None] - y) / a
    i, j = np.where(
        (dx > 0.76) & (dx < 1.45) & (dy < 0.35) & (abs(d[:, None] - d) < 0.48 * a)
    )
    for k, l in zip(ix[i], ix[j]):
        yield arr[[l, k]]


def _endpoints(g, arr):
    """Measure the cap and base and check the intervening glass and printed panel."""
    x, y, w = arr.T[:3, :, None, None]
    us = np.linspace(-0.5, 0.5, 11)[None, None]
    vs = np.arange(-16, 39)[None, :, None] / 10
    ux, vy = np.broadcast_arrays(x + us * w, y + vs * w)
    m = (
        cv.remap(
            g,
            ux.reshape(len(x), -1).astype("f"),
            vy.reshape(len(x), -1).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(ux.shape)
        .astype("f")
    )
    n = m[:, :16, 4:7].mean(2)
    b = m[:, 16:, 2:9]
    core = b.mean(2)
    q = n[:, :9] - n[:, 3:12]
    top = 14 - q.argmax(1)
    cap = q.max(1)
    step = b[:, 21:] - b[:, 17:-4]
    fit = step.mean(2) - 0.4 * step.std(2) - 0.2 * b[:, 21:].std(2)
    foot = fit.argmax(1) + 19
    closure = fit.max(1)
    bright = core[:, 9:18].max(1) - core[:, 5:8].mean(1)
    glass = core[np.arange(len(x)), foot - 2] - core[:, 5:8].mean(1)
    upper = n[:, 10:15].mean(1)
    low = core[:, 5:8].mean(1)
    fore = core[np.arange(len(x)), foot + 2]
    return np.column_stack(
        [arr[:, :4], top, cap, foot, closure, bright, glass, upper, low, fore]
    )


def _fit(x, y, w, neck, foot, band=None):
    """Build a bottle with a separate neck and any measured label."""
    heights = np.array([y, neck, neck + 0.32 * w, foot - 0.07 * w, foot])
    slices = np.array([0.20, 0.20, 0.50, 0.50, 0.42]) * w

    def polygon(heights, slices):
        return np.vstack(
            [
                np.column_stack([x - slices, heights]),
                np.column_stack([x + slices, heights])[::-1],
            ]
        )

    out = [
        ("bottle", polygon(heights, slices)),
        ("bottle_neck", polygon(heights[:2], slices[:2])),
    ]
    if band:
        y, b, r = band
        out.append(("bottle_label", polygon(np.array([y, b]), np.array([r, r]))))
    return out


def _labelpairs(g, labels):
    """The two independent caps and bases must agree in height."""
    if len(labels) < 2:
        return
    rows = _measure(g, labels)
    x, y, d, e, w, c, n, f, fd, edge, drop, glass, std, band = rows.T
    good = (
        (fd > 45)
        & (drop > 30)
        & (edge > 0)
        & (band > 70)
        & (glass < 50)
        & (std < 30)
        & (c >= 9)
        & (c <= 22)
        & (f < 9)
        & (w > 4.5)
    )
    for pair in _together(rows[good]):
        x, y, d, e, w, c, n, f, fd, edge, drop, glass, std, band = pair.T
        top = y - c * w * 0.1
        foot = y + e + f * w * 0.1
        neck = y - (n - 2) * w * 0.1
        if (
            top.min() < 0
            or foot.max() >= len(g)
            or np.ptp(top) > 0.40 * w.mean()
            or np.ptp(foot) > 0.24 * w.mean()
        ):
            continue
        if min(fd) < 60 or min(drop) < 40 or max(edge) < 20:
            continue
        # A panel above the inferred base must connect to its own neck.
        # Bright signs and repeated keys can produce similar bands but
        # interrupt the shaft or repeat immediately above and below it.
        xc = x + (d - 1) / 2
        axis = _sample(g, xc[:, None], np.linspace(top + 1, y - 1, 12).T - 0.5)
        low = _sample(g, xc[:, None], (y - 0.5 - 0.22 * w)[:, None])
        if np.any(np.median(axis, axis=1) - low[:, 0] > 0.6 * band):
            continue
        sx, sy, sw, sh = labels.T
        stacked = (
            (abs(xc[:, None] - (sx + (sw - 1) / 2)) < 0.55 * w[:, None])
            & (abs(sw - d[:, None]) < 0.4 * d[:, None])
            & (abs(sh - e[:, None]) < 0.4 * e[:, None])
        )
        gap = abs(sy + sh / 2 - (y + e / 2)[:, None]) / e[:, None]
        if (stacked & (gap > 0.85) & (gap < 2.0)).any():
            continue
        for j in (0, 1):
            score = float(min(fd[j], drop[j], band[j]) / 255)
            yield (
                score,
                _fit(
                    x[j] + d[j] / 2,
                    top[j],
                    w[j],
                    neck[j],
                    foot[j],
                    (y[j], y[j] + e[j], d[j] / 2),
                ),
            )


def _shoulders(g, s):
    """Use the geometric shoulder cue when the paper band is not a solid region."""
    if len(s) < 2:
        return
    for pair in _duos(_parts(g, s)):
        x, y, w, c, th, top, light, env, turn, foot, step, rough, est = pair.T
        if not (
            env.min() > 0.68
            and th.min() > 20
            and top.min() > 18
            and turn.min() > 22
            and foot.min() > 20
            and max(light) < 14
            and abs(step).max() < 45
            and rough.max() < 24
            and abs(w[0] - w[1]) < 0.35 * w.mean()
            and abs(est[0] * w[0] - est[1] * w[1]) < 0.6 * 8 * w.mean()
        ):
            continue
        a = _endpoints(g, pair)
        x, y, w, c, t, cap, f, foot, bright, glass, neck, body, fore = a.T
        if not (
            min(cap) > 24
            and min(foot) > 28
            and abs(glass).max() < 58
            and abs(body - neck).max() < 40
            and np.ptp(y + f * w * 0.1) < w.mean() * 0.35
            and np.ptp(y - t * w * 0.1) < w.mean() * 0.45
            and min(bright) > 30
            and max(bright) > 80
            and min(fore - body) > 45
        ):
            continue
        for j in (0, 1):
            yield (
                float(c[j]),
                _fit(
                    x[j] + 0.5,
                    y[j] + 0.5 - t[j] * w[j] * 0.1,
                    w[j],
                    y[j] + 0.5,
                    y[j] + 0.5 + f[j] * w[j] * 0.1,
                ),
            )


def propose(gray):
    """Yield (score, parts) with the shell first, followed by its children.

    Each part is a (role, polygon) pair in unpadded pixel coordinates.
    A panel belongs to the bottle only when both of its edges were measured.
    """
    g = gray
    labels = _bands(g)
    if len(labels) >= 2:
        labels = _detect(g, labels)
    seeds = _starts(g)
    seen = []
    for score, fam in sorted(
        [*_labelpairs(g, labels), *_shoulders(g, seeds)], key=lambda v: -v[0]
    ):
        q = fam[1][1]
        if any(
            np.linalg.norm(q.mean(0) - b.mean(0))
            < 1.5 * max(np.ptp(q[:, 0]), np.ptp(b[:, 0]))
            for b in seen
        ):
            continue
        seen.append(q)
        yield score, [(role, np.clip(poly, 0, g.shape[::-1])) for role, poly in fam]


def combined(gray):
    """Preserve prior isolated and row fits when they already own a neck."""
    prior = []
    for score, fam in bottle_row_shape.combined(gray):
        prior.append(fam[1][1])
        yield score, fam
    for score, fam in propose(gray):
        neck = fam[1][1]
        if not any(
            np.linalg.norm(neck.mean(0) - other.mean(0))
            < max(np.ptp(neck[:, 0]), np.ptp(other[:, 0]))
            for other in prior
        ):
            yield score, fam
