"""Find upright stemware using a narrow support, bulging walls and a rim.

Fit contours at the unpadded working resolution. Inside contrast can
reverse on transparent glass, so edge evidence is axial, not directional.
A foreshortened or occluded foot can support a shaft without supplying
enough evidence to assign the foot its own visible outline.
"""

import cv2 as cv
import numpy as np


def _stems(g):
    """Suppress walls, repeated bars and gratings flanking a vertical ridge."""
    t = np.zeros_like(g, dtype="f")
    for k in (1, 2, 3):
        a = g[:, k:-k].astype("f")
        u = a - g[:, : -2 * k]
        v = a - g[:, 2 * k :]
        r = np.where(u * v > 0, np.sign(u) * np.minimum(np.abs(u), np.abs(v)), 0)
        t[:, k:-k] = np.where(np.abs(r) > np.abs(t[:, k:-k]), r, t[:, k:-k])
    strength = np.abs(cv.blur(np.clip(t / 27, -1, 1), (1, 9)))
    gx, gy = [cv.Sobel(g, cv.CV_32F, x, 1 - x, ksize=3, scale=1 / 4) for x in (1, 0)]
    stuff = cv.blur(np.minimum(np.abs(gx) + np.abs(gy), 40), (5, 11)) / 40
    flank = np.roll(stuff, 5, 1) + np.roll(stuff, -5, 1)
    score = strength - 0.22 * flank
    y, x = np.nonzero(
        (score == cv.dilate(score, np.ones((9, 5), "u1"))) & (score > 0.19)
    )
    keep = (y > 15) & (y < g.shape[0] - 4) & (x > 6) & (x < g.shape[1] - 6)
    y, x = y[keep], x[keep]
    # A uniformly lit stem can produce a plateau of tied maxima. Collapse
    # connected ties before applying the search budget, so other glasses
    # still get independent proposals.
    if len(x) > 24 and len(np.unique(score[y, x])) < len(x):
        peaks = np.zeros(g.shape, "u1")
        peaks[y, x] = 1
        _, _, _, centers = cv.connectedComponentsWithStats(peaks)
        x, y = np.rint(centers[1:].T).astype(int)
    indices = score[y, x].argsort()[::-1][:24]
    return np.column_stack((x, y, score[y, x]))[indices].astype("f"), gx, gy, t


# Each expected outward normal is used modulo pi.
def _field(gx, gy):
    d2 = gx * gx + gy * gy
    norm = 1 / (d2 + 13**2)
    field = cv.merge(((gx * gx - gy * gy) * norm, 2 * gx * gy * norm, d2 * norm))
    return cv.GaussianBlur(field, (5, 5), 0.85)


def _read(f, x, y, dx, dy):
    a, b, s = cv.split(cv.remap(f, x, y, cv.INTER_LINEAR))
    return (
        0.65 * ((dx * dx - dy * dy) * a + (2 * dx * dy) * b) / (dx * dx + dy * dy)
        + 0.35 * s
    )


def _curve(f, z):
    x, y, w = z.T[:3, :, None]
    u = np.array(
        [0.12, 0.23, 0.32, 0.395, 0.455, 0.49, 0.50, 0.49, 0.46, 0.415, 0.37], dtype="f"
    )
    v = np.array(
        [0.02, 0.06, 0.12, 0.19, 0.28, 0.39, 0.54, 0.70, 0.89, 1.09, 1.24], dtype="f"
    )
    dx, dy = np.gradient(v), np.gradient(u)
    u = np.r_[-u, u]
    v = np.r_[v, v]
    dx = np.r_[dx, dx]
    dy = np.r_[-dy, dy]
    a = _read(f, x + u * w, y - v * w, dx, dy)
    left, right = np.split(a, 2, axis=1)
    both = 0.5 * (left + right)
    lower = both[:, :6].mean(1)
    upper = both[:, 6:].mean(1)
    side = np.minimum(left.mean(1), right.mean(1))
    return np.column_stack((lower, upper, side))


def _grid(a, wx, wy, ww):
    u, v, t = np.array(np.meshgrid(wx, wy, ww), "f").reshape(3, -1)
    z = np.repeat(a, len(t), 0)
    z[:, 2] = np.tile(t, len(a)) * (z[:, 2] if a.shape[1] > 3 else 1)
    z[:, 0] += np.tile(u, len(a)) * z[:, 2]
    z[:, 1] += np.tile(v, len(a)) * z[:, 2]
    return z


def _lookup(g):
    """Propose a flaring bowl above each thin, vertical luminance ridge."""
    if min(g.shape) < 20:
        return
    a, gx, gy, t = _stems(g)
    if not len(a):
        return None
    f = _field(gx, gy)
    z = _grid(a, [0], np.arange(-0.7, -0.1, 0.085), np.geomspace(15, 47, 11)[2:])
    x, y, w = z.T
    z = z[
        (x > 0.47 * w)
        & (x < g.shape[1] - 0.47 * w)
        & (y > 1.05 * w)
        & (y < g.shape[0] - 0.48 * w)
    ]
    if not len(z):
        return None
    s = _curve(f, z)
    val = s @ np.array([0.40, 0.37, 0.23], "f")
    return _refine(z, val, t, f, g)


def _refine(z, val, t, f, g):
    # Adjust scale and junction position at a finer spacing.
    keep = val > 0.365
    if not np.any(keep):
        return None
    ix = np.flatnonzero(keep)
    if len(ix) > 28:
        ix = ix[np.argpartition(val[ix], -28)[-28:]]
    z = _grid(
        np.column_stack((z[ix], val[ix])),
        [-0.045, 0, 0.045],
        [-0.045, 0, 0.045],
        [0.95, 1, 1.05],
    )
    s = _curve(f, z)
    val = s @ np.array([0.4, 0.37, 0.23], "f")
    ix = val.reshape(-1, 27).argmax(1) + 27 * np.arange(len(z) // 27)
    ix = ix[val[ix] > 0.47]
    if not len(ix):
        return
    x, y, w = z[ix, :3].T[:, :, None]
    # Rim support
    u = np.linspace(-0.35, 0.35, 10, dtype="f")
    v = np.arange(0.94, 1.58, 0.035, dtype="f")
    a = _read(
        f, x + w * np.tile(u, len(v)), y - w * np.repeat(v, len(u)), 0, 1
    ).reshape(len(x), len(v), -1)
    lip = a.mean(2)
    best = lip.argmax(1)
    rim = lip.max(1)
    h = v[best]
    # Foot and stem
    theta = np.arange(20, dtype="f") * np.pi / 10
    dx, dy = np.cos(theta), np.sin(theta)
    v = np.arange(0.50, 1.19, 0.045, dtype="f")
    u = np.array([0.05, 0.10, 0.16], dtype="f")
    foot = _read(
        f,
        x + w * np.tile(0.36 * dx, len(v) * len(u)),
        y + w * (v[:, None, None] + dy * u[:, None]).ravel(),
        np.tile(dx * u[:, None].ravel().reshape(-1, 1), (len(v), 1)).ravel(),
        np.tile(0.36 * dy, len(v) * len(u)),
    ).reshape(len(x), len(v), len(u), -1)
    foot = foot.mean(3)
    k = foot.argmax(2)
    foot = foot.max(2)
    dist = np.arange(0.08, 1.2, 0.033, dtype="f")
    offset = np.arange(-5, 6, dtype="f")
    xx = (x + np.tile(offset, len(dist))).astype("f")
    yy = (y + w * np.repeat(dist, len(offset))).astype("f")
    shaft = cv.remap(t, xx, yy, cv.INTER_LINEAR).reshape(len(x), len(dist), -1)
    core = np.clip(shaft[:, :, 3:8] / 23, -1, 1)
    strong = np.max(np.abs(core), 2)
    flank = np.minimum(np.abs(shaft[:, :, [0, 1, 2, 8, 9, 10]]) / 23, 1).mean(2)
    sel = ((dist[None, :] < v[:, None] - 0.06) * 1.0).astype("f")
    sel /= sel.sum(1, keepdims=True)
    uniform = np.max(np.abs(np.cumsum(core, axis=1)), 2)[
        :, sel.astype(bool).sum(1) - 1
    ] / sel.astype(bool).sum(1)
    contrast = (strong - 0.80 * flank) @ sel.T
    stem = 0.55 * contrast + 0.45 * uniform
    fit = foot + 0.45 * stem
    fit[y + w * v > t.shape[0] - 1] = -1
    j = fit.argmax(1)
    r = np.arange(len(x))
    base = foot[r, j]
    length = v[j]
    radius = u[k[r, j]]

    keep = (
        (rim > 0.26)
        & (base > 0.22)
        & (stem[r, j] > 0.28)
        & (x.ravel() > 0.6 * w.ravel())
        & (x.ravel() + 0.6 * w.ravel() < f.shape[1])
        & (y.ravel() > w.ravel() * h - 1)
    )
    if not keep.any():
        return
    params = np.column_stack(
        (x, y, w, h, length, radius, val[ix], rim, base, stem[r, j])
    )[keep]
    return np.column_stack(
        (params, _measure(g=g, z=params, f=f), _detail(z=params, f=f))
    )


def _measure(g, z, f):
    x, y, w, h, length, _r = z[:, :6].T[:, :, None].astype("f")

    # sampled bilateral profile. normalized crosscorrelation of brightness offsets near perimeter
    def sample(u, v):
        uu = (x + w * u).astype("f")
        vv = (y + w * v).astype("f")
        return cv.remap(
            g.astype("f"), uu, vv, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )

    a, b = np.meshgrid(np.arange(0.02, 0.7, 0.04), np.arange(-1.15, 0.02, 0.038))
    a, b = a.ravel(), b.ravel()
    left, right = [sample(a * k, b) for k in (-1, 1)]

    def corr(left, r):
        left = left - left.mean(1, keepdims=True)
        r = r - r.mean(1, keepdims=True)
        return (left * r).mean(1) / np.sqrt(
            (left * left).mean(1) * (r * r).mean(1) + 256
        )

    sym2 = corr(left, right)
    # direction at bottom round edges
    d = np.linspace(0.18, 1.20, 12, dtype="f")
    dx = np.sin(d)
    dy = np.cos(d)
    u = w * 0.485 * dx
    v = y - w * (0.485 * (1 - dy))
    k = np.array([-1, 1])
    xx = x[:, None, :] + u[:, None, :] * k[:, None]
    vv = np.repeat(v[:, None, :], 2, 1)
    _ai, bi, _ei = cv.split(
        cv.remap(
            f,
            xx.reshape(len(x), -1).astype("f"),
            vv.reshape(len(x), -1).astype("f"),
            cv.INTER_LINEAR,
        )
    )
    tilted = bi.reshape(len(x), 2, -1) * k[:, None]
    roundness = tilted.mean((1, 2))

    # Compare central and peripheral edge strengths
    def field(u, v):
        return cv.remap(
            f, x + w * u.astype("f"), y + w * v.astype("f"), cv.INTER_LINEAR
        )

    # rim and base horizontal continuation
    c, d = np.meshgrid(np.arange(0.49, 0.83, 0.04), np.arange(-0.07, 0.08, 0.025))
    c, d = c.ravel(), d.ravel()
    horiz = field(np.r_[c, -c], np.r_[d, d] - h)
    after = -horiz[:, :, 0].mean(1)
    horiz = field(np.r_[c, -c], np.r_[d, d] + length)
    under = -horiz[:, :, 0].mean(1)
    return np.column_stack((sym2, roundness, after, under))


def _detail(z, f):
    x, y, w, h, _length, _r = z[:, :6].T[:, :, None].astype("f")
    # nearby rising bilateral walls
    ys = np.linspace(0.43, 1, 19, dtype="f")[:, None]
    xs = np.linspace(0.17, 0.62, 17, dtype="f")
    u, v = np.meshgrid(xs, ys)
    u = np.r_[u.ravel(), -u.ravel()]
    v = -np.tile(v.ravel(), 2)
    xx = x + w * (u - 0.14 * np.sign(u) * (-v - 0.6))
    yy = y + w * v * h
    vis = cv.remap(f, xx, yy, cv.INTER_LINEAR)
    A = vis[:, :, 0].reshape(len(x), 2, len(ys), len(xs))
    vertical = A.mean(2).max(2).min(1)
    # horizontal fill line
    u, v = np.meshgrid(
        np.linspace(-0.29, 0.29, 13, dtype="f"), np.linspace(0.16, 0.88, 20, dtype="f")
    )
    xx = x + w * u.ravel()
    yy = y - w * v.ravel()
    a = cv.remap(f, xx, yy, cv.INTER_LINEAR)[:, :, 0].reshape(len(x), 20, -1)
    fill = -a.mean(2).min(1)
    return np.column_stack((vertical, fill))


def _pick(z):
    if z is None:
        return
    (
        x,
        y,
        w,
        h,
        _length,
        _r,
        bowl,
        rim,
        base,
        stem,
        sym,
        rnd,
        after,
        under,
        vertical,
        fill,
    ) = z.T
    # Require an isolated rim and a rounded underside on both sides.
    solid = (
        (rnd > 0.30)
        & (bowl > 0.50)
        & ((bowl > 0.55) | (rnd > 0.40))
        & (sym > 0.50)
        & (rim > 0.32)
        & (base > 0.265)
        & (abs(after) < 0.25)
        & (abs(under) < 0.32)
        & (vertical > 0.48)
        & (stem > 0.32)
    )
    solid &= ((w > 25) & ((fill > 0.34) | ((rnd > 0.38) & (base > 0.4)))) | (
        (fill > 0.58) & (sym > 0.65) & (bowl > 0.54) & (w > 20)
    )
    solid &= h > 1.04
    # A neighbor still needs its own stem, filled bowl, rim and base.
    sidekick = (
        (rnd > 0.32)
        & (bowl > 0.52)
        & (sym > 0.48)
        & (rim > 0.36)
        & (base > 0.28)
        & (vertical > 0.40)
        & (stem > 0.40)
        & (fill > 0.35)
        & (h > 1.04)
    )
    score = (
        0.4 * bowl
        + 0.17 * rim
        + 0.19 * base
        + 0.24 * stem
        + 0.22 * rnd
        + 0.14 * sym
        + 0.19 * vertical
    )
    accepted = []
    for j in np.argsort(-score + ~solid):
        if not solid[j] and not (
            sidekick[j]
            and any(
                solid[k]
                and 0.78 < w[j] / w[k] < 1.28
                and abs(y[k] - y[j]) < 0.45 * w[j]
                and abs(x[j] - x[k]) < 2.5 * w[j]
                for k in accepted
            )
        ):
            continue
        if any(
            abs(x[j] - x[k]) < 0.48 * (w[j] + w[k]) and abs(y[j] - y[k]) < 0.9 * w[j]
            for k in accepted
        ):
            continue
        accepted.append(j)
        yield float(score[j]), z[j]


def _parts(g, z):
    x, y, w, h, length, r = z[:6]
    a = 0.04

    def polygon(points):
        return np.clip(np.array(points) * w + [x + 0.5, y + 0.5], [0, 0], g.shape[::-1])

    def mirror(points):
        return polygon(points + [(-u, v) for u, v in points[::-1]])

    def oval(v, rx, ry):
        angle = np.arange(12) * np.pi / 6
        return polygon(np.column_stack((rx * np.cos(angle), v + ry * np.sin(angle))))

    walls = [(0.39, -h), (0.50, -0.52), (0.39, -0.18)]
    # Weak elliptical support can be a coaster underneath a short glass.
    base_support = z[8]
    foot = length > 0.80 and r >= 0.08 and base_support > 0.40
    body = (
        [(a, 0), (a, length - r), (0.36, length + 0.70 * r)]
        if foot
        else [(0.23, -0.06), (a, 0), (a, length)]
    )
    outline = mirror(walls + body)
    elements = [
        ("wine_glass", outline),
        (
            "glass_bowl",
            mirror(
                [
                    (0.39, -h),
                    (0.48, -0.78),
                    (0.50, -0.50),
                    (0.44, -0.25),
                    (0.27, -0.08),
                    (0.08, 0),
                ]
            ),
        ),
        ("glass_rim", oval(-h, 0.39, 0.055)),
        ("glass_stem", mirror([(a, -0.01), (a, length)])),
    ]
    if foot:
        elements.append(("glass_foot", oval(length, 0.36, r)))
    return elements


def propose(gray):
    """Yield a score and editable outlines in absolute pixel coordinates."""
    for score, z in _pick(_lookup(gray)):
        yield score, _parts(gray, z)
