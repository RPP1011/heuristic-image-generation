"""Freestanding keyboards from projected key rows and casing boundaries.

Input is an unpadded gray image with a long side of 160 pixels. The first
shape is the casing and each following keycap is a measured child of it.
All coordinates are in input pixels. This rule does not guess key legends.
"""

import cv2 as cv
import numpy as np

from .button_shape import bands, key_contrast
from .seat_shape import read


def _fields(g, rows):
    """Link key patches with nearby origins and similar projected pitch."""
    patches = key_contrast(g, rows)
    if not patches:
        return
    patches = sorted(patches, reverse=True, key=lambda pair: pair[0])
    vals = np.array([[s, *r[:6], *r[6]] for s, r in patches])
    vals = vals[
        (abs(vals[:, 5]) < abs(vals[:, 4]) * 1.35) & ((vals[:, 8] - vals[:, 7]) <= 7)
    ]
    if not len(vals):
        return
    s, q, x, y, u, v, pol, top, mid, _ = vals.T
    pitch = np.hypot(u, v)
    x = x + 2.5 * u - 0.2 * mid * v
    y = y + 2.5 * v + 0.2 * mid * u
    ox = (u[:, None] * v - v[:, None] * u) / (pitch[:, None] * pitch)
    same = (
        (abs(ox) < 0.16)
        & (abs(1 - pitch[:, None] / pitch) < 0.18)
        & (pol[:, None] == pol)
    )
    dx = x - x[:, None]
    dy = y - y[:, None]
    t = (dx * u[:, None] + dy * v[:, None]) / pitch[:, None] ** 2
    z = (dy * u[:, None] - dx * v[:, None]) / pitch[:, None] ** 2
    same &= (abs(t) < 12) & (abs(z) < 2.5)
    n = same.sum(1)
    taken = np.zeros(len(vals), bool)
    for j in np.argsort(-(s + 0.005 * n + 0.1 * q)):
        if taken[j] or n[j] < 2:
            continue
        idx = same[j]
        taken |= idx
        h = (mid[j] - top[j]) * 0.2
        if h > 1 or abs(v[j]) > 0.8 * abs(u[j]) or pitch[j] < 3.5:
            continue
        # Sparse, widely separated patches need intervening support.
        if np.ptp(t[j, idx]) > 3 * n[j] or s[j] < 0.72:
            continue
        basis = np.array([[u[j], v[j]], [-v[j] * h, u[j] * h]])
        if u[j] < 0:
            basis = -basis
        yield np.array([x[j], y[j]]), basis, pol[j]


def _sample(g, xy, basis):
    """Measure the board and its surroundings at eight samples per pitch."""
    t = np.arange(-160, 161) / 8
    z = np.arange(-80, 81)[:, None] / 8
    xx = xy[0] + basis[0, 0] * t + basis[1, 0] * z
    yy = xy[1] + basis[0, 1] * t + basis[1, 1] * z
    ok = (xx >= 0) & (yy >= 0) & (xx < g.shape[1] - 1) & (yy < g.shape[0] - 1)
    return read(g, xx, yy), ok


def _support(a, ok):
    """Validate stagger and the perpendicular spacing of the rows.

    Vertical bars can repeat at key spacing but keep the same horizontal
    phase in every row. Purely diagonal grids lack separate horizontal gaps.
    """
    if ok[56, 120:200].mean() < 0.9:
        return False
    high = a - cv.GaussianBlur(a, (0, 0), 4)
    keys = high[56:104, 120:200]
    amp = keys.std() + 1e-4
    phase = np.fft.rfft(keys * np.hanning(80), axis=1)[:, 10] / 40
    if abs(phase).mean() < 0.175 * amp or abs(phase.mean()) > 0.5 * abs(phase).mean():
        return False
    vertical = abs(np.fft.rfft(keys.mean(1), n=192)) / 48
    if vertical[19:27].max() < 0.16 * amp:
        return False
    # A freestanding board has a visible rear boundary against a separate
    # surface. An uninterrupted smooth deck above the keys is ambiguous.
    above = a[8:48, 120:200]
    below = a[112:152, 120:200]
    # A plain desk can instead continue with matching contrast beyond both
    # casing edges. Require in-frame samples outside both edges for this.
    plain = (
        np.ptp(above) < 3
        and np.ptp(below) < 3
        and abs(above.mean() - below.mean()) < 5
        and ok[32:129, 120:200].all()
    )
    return plain or (
        above.std() >= 1.8 * amp
        and abs(np.diff(above, axis=1)).mean() >= 0.08 * amp
        and below.std() >= 0.5 * amp
    )


def _casing(g, xy, basis):
    """Trace both long borders, allowing the front to meet the frame."""
    scores = []
    edges = []
    for side in [-1, 1]:
        d = np.arange(1.9, 4.4, 0.1)[:, None, None]
        k = np.arange(-0.15, 0.151, 0.03)[None, :, None]
        t = np.linspace(-6.2, 6.2, 50)
        z = side * d + k * t
        x = xy[0] + basis[0, 0] * t + basis[1, 0] * z
        y = xy[1] + basis[0, 1] * t + basis[1, 1] * z
        ok = (x > 0) & (y > 0) & (x < g.shape[1] - 1) & (y < g.shape[0] - 1)
        u, v = basis[0]
        diff = read(g, x + v * 0.22, y - u * 0.22) - read(g, x - v * 0.22, y + u * 0.22)
        match = np.maximum(((diff > 4) & ok).mean(2), ((diff < -4) & ok).mean(2))
        match += 0.68 * (~ok).mean(2)
        scores.append(match.max())
        # Favor the outer edge of a six-row panel over an internal gap.
        merit = match - 0.1 * abs(d[:, 0] - 3.5) - 0.32 * abs(k[0, :, 0])
        i, j = np.unravel_index(merit.argmax(), merit.shape)
        edges.append((np.clip(d[i, 0, 0] + 0.25, 3.2, 4.5) * side, k[0, j, 0] * 0.5))
    return min(scores), np.mean(scores), edges


def _cap_support(a, pol):
    im = a * pol
    f = im[4:-4, 4:-4]
    delta = np.stack(
        [f - im[4:-4, :-8], f - im[4:-4, 8:], f - im[:-8, 4:-4], f - im[8:, 4:-4]]
    )
    # Four surrounding gaps. Favor real support on all sides over a
    # single very strong edge on an otherwise featureless surface.
    qual = delta.min(0) + delta.mean(0) * 0.25
    feat = np.clip((delta.min(0) - 1) / 5, 0, 1)
    peaks = feat[:, 116:196].reshape(len(feat), 10, 8).sum(1).max(1)
    rows = []
    for r in np.argsort(-peaks):
        if abs(r - 76) > 25 or peaks[r] < 3.5 or any(abs(r - q) < 5 for q in rows):
            continue
        rows.append(r)
    # Compare the two possible polarities. A narrow gap intersection
    # can be an extremum too, but loses contrast just off center.
    inner = 0.25 * (im[3:-5, 3:-5] + im[5:-3, 3:-5] + im[3:-5, 5:-3] + im[5:-3, 5:-3])
    edge = f - delta.mean(0)
    area = (inner - edge)[58:95, 116:196]
    v = qual[58:95, 116:196]
    local = (v > 4) & (v == cv.dilate(v, np.ones((7, 7), "u1")))
    clarity = np.median(area[local]) if local.any() else 0.0
    return qual, len(rows), peaks[rows].sum(), clarity


def _limits(g, xy, plane, img):
    hp = abs(img[:, 4:] + img[:, :-4] - 2 * img[:, 2:-2])
    power = np.clip(hp[65:96], 0, 24).mean(0)
    amplitude = max(4, power[126:190].mean())
    bounds = []
    for s in (-1, 1):
        power_side = power[158::s]
        texture = np.clip(
            np.convolve(power_side, np.ones(16) / 16, mode="same") / amplitude, 0, 1
        )
        # Choose near a change in texture or a coherent terminal edge
        y = np.arange(-2.5, 2.6, 0.2)
        d = np.arange(4.5, 16.01, 0.125)[:, None, None]
        k = np.arange(-0.5, 0.51, 0.1)[None, :, None]
        xx = d * s + k * y
        coords = xy + xx[..., None] * plane[0] + y[:, None] * plane[1]
        x0, y0 = np.moveaxis(coords, -1, 0)
        inside = (x0 > 0) & (y0 > 0) & (x0 < g.shape[1] - 1) & (y0 < g.shape[0] - 1)
        delta = read(g, x0 + 0.23 * plane[0, 0], y0 + 0.23 * plane[0, 1]) - read(
            g, x0 - 0.23 * plane[0, 0], y0 - 0.23 * plane[0, 1]
        )
        evidence = np.maximum(
            ((delta > 6) & inside).mean(2), ((delta < -6) & inside).mean(2)
        )
        ix = np.rint(8 * d[:, 0, 0]).astype("i")
        fall = texture[ix - 12] - texture[ix + 12]
        prior = np.exp(-(((d[:, 0, 0] - 10) / 5) ** 2))
        scores = (
            0.6 * evidence
            - 0.2 * abs(k[0, :, 0])
            + (0.26 * fall + 0.32 * prior)[:, None]
        )
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        bounds.append(d[i, 0, 0] if scores[i, j] > 0.68 else 10)
    left, right = bounds
    return max(left, 7.5), max(right, 7.5)


def _outline(g, xy, a, img, edges):
    (top, kt), (bottom, kb) = edges
    left, right = _limits(g, xy, a, img)
    q = (
        np.array(
            [
                [-left + 0.5, top - left * kt],
                [right - 0.5, top + right * kt],
                [right + 0.5, bottom + right * kb],
                [-left - 0.5, bottom - left * kb],
            ]
        )
        @ a
        + xy
        + 0.5
    )
    frame = np.array([[0, 0], [g.shape[1], 0], g.shape[::-1], [0, g.shape[0]]], "f")
    _area, r = cv.intersectConvexConvex(q.astype("f"), frame)
    return r.reshape(-1, 2).clip([0, 0], g.shape[::-1])


def _caps(g, xy, a, qual, ok):
    y, x = np.nonzero((qual == cv.dilate(qual, np.ones((7, 7), "u1"))) & (qual > 4))
    good = (abs(y - 76) < 21) & (abs(x - 156) < 58) & ok[y + 4, x + 4]
    x, y = x[good], y[good]
    same = (
        (abs(y - y[:, None]) < 2.5)
        & (abs(x - x[:, None]) > 5)
        & (abs(x - x[:, None]) < 11)
    )
    taken = np.zeros(len(y), bool)
    found = 0
    for j in np.argsort(-(qual[y, x] * same.sum(1))):
        if taken[j] or same[j].sum() < 2:
            continue
        taken |= (abs(y - y[j]) < 6) & (abs(x - x[j]) < 6)
        point = np.array([x[j] - 156, y[j] - 76]) / 8
        cap = (
            xy
            + (
                point
                + np.array([[-0.35, -0.33], [0.35, -0.33], [0.35, 0.33], [-0.35, 0.33]])
            )
            @ a
            + 0.5
        )
        if np.any(cap < 0) or np.any(cap > g.shape[::-1]):
            continue
        yield "keycap", cap
        found += 1
        if found >= 32:
            return


def _measure(g, rows):
    for xy, basis, pol in _fields(g, rows):
        a, ok = _sample(g, xy, basis)
        if not _support(a, ok):
            continue
        qual, n, coverage, clarity = _cap_support(a, pol)
        if not 4 <= n <= 6 or coverage < 22:
            continue
        low, score, edges = _casing(g, xy, basis)
        if low < 0.78 or score < 0.87:
            continue
        other, _, _, contrast = _cap_support(a, -pol)
        if contrast > 1.25 * clarity:
            qual = other
        caps = list(_caps(g, xy, basis, qual, ok))
        if len(caps) < 8:
            continue
        shape = _outline(g, xy, basis, a, edges)
        # Never place a measured child beyond a cropped casing.
        caps = [
            (role, q)
            for role, q in caps
            if all(
                cv.pointPolygonTest(shape.astype("f"), tuple(map(float, pt)), False)
                >= 0
                for pt in q
            )
        ]
        if len(caps) < 8:
            continue
        yield float(score), [("keyboard", shape), *caps]


def _merge(options):
    seen = []
    for score, fam in options:
        p = fam[0][1].astype("f")
        if any(cv.intersectConvexConvex(p, q)[0] > 0 for q in seen):
            continue
        seen.append(p)
        yield score, fam


def propose(gray):
    """Yield (score, [(role, polygon), ...]) per keyboard and its keys."""
    if min(gray.shape) < 12:
        return
    g = gray.astype("f")
    yield from _merge(_measure(g, bands(g)))
