"""Converging chair spindles cropped by the lower image boundary.

A slanted dining-chair back changes pitch across the image. Measure four
separate edges, verify their convergence in the image, and trace individual
spindles relative to this change in pitch. Coordinates are in unpadded pixels.
"""

import cv2 as cv
import numpy as np

from .seat_shape import read


def lines(g):
    """Detect vertical and oblique edges with a signed light-to-dark direction."""
    r = cv.createLineSegmentDetector(
        cv.LSD_REFINE_NONE, 0.92, 0.6, 1, 22.5, 0, 0.5
    ).detect(np.ascontiguousarray(g))[0]
    if r is None:
        return np.empty((0, 5))
    x, y, x1, y1 = r.reshape(-1, 4).T
    a = (abs(y1 - y) >= 6) & (abs(x1 - x) < 0.5 * abs(y1 - y))
    dx = (x1[a] - x[a]) / (y1[a] - y[a])
    return np.stack(
        [
            (x1[a] + x[a]) / 2,
            (y1[a] + y[a]) / 2,
            dx,
            np.abs(y1[a] - y[a]),
            np.sign(y1[a] - y[a]),
        ],
        1,
    )


def anchors(segments):
    if len(segments) < 4 or len(segments) > 330:
        return
    x, y, t, h, s = segments.T
    # Require evidence for both interior members of a four-rod run.
    u = y - h * 0.5
    b = y + h * 0.5
    top = np.maximum(u[:, None], u)
    bot = np.minimum(b[:, None], b)
    cy = (top + bot) * 0.5
    pos = x + (cy - y) * t
    w = (pos - pos.T) / 3
    dt = (t - t[:, None]) / 3
    keep = (
        (w >= 3)
        & (w <= 32)
        & (bot - top > 1.4 * w)
        & (bot - top >= 9)
        & (abs(dt) < 0.2)
        & (dt < 0.08)
        & (s[:, None] == s)
    )
    j, k = np.where(keep)
    if not len(j):
        return
    p = w[j, k, None]
    a = dt[j, k, None]
    dx = pos[k, j, None]
    vv = cy[j, k, None]
    zz = x + t * (vv - y)
    u0 = top[j, k, None]
    b0 = bot[j, k, None]
    d = (zz - dx) / p
    n = np.rint(d)
    err = abs(d - n)
    tilt = abs(t - t[j, None] - a * n)
    agree = (
        (np.minimum(b, b0) - np.maximum(u, u0) > p * 0.95)
        & (s == s[j, None])
        & (err < 0.2)
        & (tilt < 0.1)
        & (h > p * 1.4)
    )
    q = agree * (1 - err - tilt * 0.5 + 0.025 * np.minimum(h / p, 8))
    between = [q * (n == i) for i in [1, 2]]
    left, right = [r.argmax(1) for r in between]
    ok = (between[0].max(1) > 0) & (between[1].max(1) > 0)
    for z in np.flatnonzero(ok):
        yield [j[z], left[z], right[z], k[z]]


def metrics(g, a):
    """Require support along each of the four edges and adjacent openings."""
    x, y, t, h, s = a.T
    u = y - h / 2
    b = y + h / 2
    cy = np.median(y)
    xx = x + t * (cy - y)
    p = (xx[-1] - xx[0]) / 3
    dt = (t[0] - t[-1]) * 0.3 + (t[1] - t[2]) * 0.1
    up = np.median(u)
    lo = np.median(b)
    if p <= 3 or dt <= 0.018 or lo - up < 2.15 * p:
        return
    narrowing = dt * (lo - up) / p
    if narrowing < 0.1 or len(g) - 1 - lo > p:
        return
    # Sample along strips between common upper and lower supports.
    v = np.linspace(0.05, 0.95, 21)
    yy = up + (lo - up) * v
    center = xx[:, None] + (yy - cy) * t[:, None]
    pitch = p - dt * (yy - cy)
    off = np.arange(-0.45, 0.81, 0.05)
    sampled = read(g, center[..., None] - s[0] * pitch[:, None] * off, yy[:, None])
    lead = sampled[:, :, :7].mean(2)
    rod = sampled[:, :, 11:15].mean(2)
    gap = sampled[:, :, 20:25].mean(2)
    contrast = 0.5 * (lead + gap) - rod
    m = max(3, np.median(contrast))
    support = np.minimum(lead - rod, gap - rod) > max(5, m * 0.16)
    continuous = support.mean(1)
    stability = rod.std(1).mean() / m
    dist = np.ptp(t + dt * np.arange(4))
    r = np.max(abs(np.diff(xx) / p - 1))
    if (
        dist >= 0.09
        or r >= 0.19
        or m <= 10
        or continuous.mean() <= 0.68
        or continuous.min() <= 0.36
        or stability >= 0.7
    ):
        return
    return narrowing, up / p, continuous.mean(), continuous.min(), stability


def select(g, segments, hypotheses):
    for h in hypotheses:
        a = segments[h]
        if a[0, 2] < a[-1, 2] + 0.045:
            continue
        confidence = metrics(g, a)
        if confidence is not None:
            yield a, confidence


def transform(a):
    """Fit the pitch and its change per row in a four-edge sample."""
    x, y, t, h, s = a.T
    top = np.median(y - h * 0.5)
    bottom = np.median(y + h * 0.5)
    cy = np.median(y)
    xx = x + t * (cy - y)
    pitch = (xx[-1] - xx[0]) / 3
    dt = (t[0] - t[-1]) * 0.3 + (t[1] - t[2]) * 0.1
    return xx.mean(), cy, pitch, t.mean(), dt, top, bottom, s[0]


def sample(g, tr, u, y):
    x, cy, p, t, d, *_ = tr
    xx = x + t * (y - cy) + u * (p - d * (y - cy))
    return read(g, xx, y)


def profile(g, tr):
    _x, _cy, _p, _t, _d, top, bottom, _s = tr
    yy = np.linspace(0.92 * top + 0.08 * bottom, 0.08 * top + 0.92 * bottom, 40)[
        :, None
    ]
    u = np.arange(-9, 9.001, 1 / 24)
    l = sample(g, tr, u, yy)
    return u, l


def crest(g, tr):
    _x, _cy, w, _t, _d, top, _bottom, _s = tr
    v = np.arange(-4.7, -0.5, 0.15)[:, None, None]
    k = np.arange(-0.4, 0.41, 0.05)[None, :, None]
    u = np.linspace(-1.65, 1.65, 21)
    yy = top + (v + k * u) * w
    hi = sample(g, tr, u, yy - w * 0.2)
    lo = sample(g, tr, u, yy + w * 0.23)
    # Seek a common transition along a sloping rail.
    delta = lo - hi
    consistent = np.sign(delta.mean(2, keepdims=True))
    edge = (consistent * delta > 5).mean(2)
    thrust = np.minimum(1, abs(delta.mean(2)) / 22)
    clear = np.maximum(0, 1 - lo.std(2) / (abs(delta.mean(2)) + 2))
    score = edge + 0.2 * thrust + 0.18 * clear
    j, l = np.unravel_index(score.argmax(), score.shape)
    return (
        score[j, l],
        v[j, 0, 0],
        k[0, l, 0],
        consistent[j, l, 0],
        delta[j, l].mean(),
        lo[j, l].std(),
        lo[j, l].mean(),
    )


def slots(g, tr):
    _u, l = profile(g, tr)
    _x, _cy, _p, _t, _d, _top, _bottom, s = tr
    # Opening width determines polarity.
    cues = []
    for pol in (-1, 1):
        f = l * pol
        j = np.rint((9 + np.arange(-1.5, 1.51, 1) + s * pol * 0.20) * 24).astype("i")
        side = (f[:, j + 10] + f[:, j - 10]) * 0.5
        mid = f[:, j]
        prox = (f[:, j + 6] + f[:, j - 6]) * 0.5
        cues.append(
            [np.median(mid - prox), np.median(mid - side), np.median(mid) * pol]
        )
    return np.round(cues, 1)


def choose(g, rs):
    for a, q in sorted(rs, key=lambda z: -(z[1][2] + z[1][3] * 0.3 + z[1][0] * 0.4)):
        sh, up, c, cmin, sig = q
        tr = transform(a)
        _x, _y, _p, t, _dt, _top, _bottom, _s = tr
        if abs(t) > 0.33:
            continue
        key = slots(g, tr)
        pol = 1 if key[1, 0] > key[0, 0] else -1
        if up < 0.8 and sh > 0.25 and sig < 0.2 and c > 0.75:
            dy = -up
            tilt = 0
        else:
            score, dy, tilt, ps, delta, _rough, _level = crest(g, tr)
            if score < 1.18 or abs(delta) < 9 or ps != pol or abs(tilt) > 0.25:
                continue
        return tr, pol, dy, tilt, c + cmin


def posts(g, tr, pol):
    """Extend the sequence outward while a corresponding edge pair persists."""
    x, cy, p, t, d, top, bottom, s = tr
    u, l = profile(g, tr)
    score0 = (l * pol).mean(0)
    center = 0.20 * s * pol
    response = score0[12:-12] - 0.5 * (score0[:-24] + score0[24:])
    mind = np.maximum(0, score0[12:-12] - np.maximum(score0[:-24], score0[24:]))
    score = 0.55 * response + 0.45 * mind
    v = u[12:-12]
    span = []
    for k in range(-7, 7):
        c = k + 0.5 + center
        ids = np.where(abs(v - c) < 0.33)[0]
        j = ids[np.argmax(score[ids])]
        rid = v[j]
        amp = score[j]
        y = (bottom + top) * 0.5
        X = x + t * (y - cy) + rid * (p - d * (y - cy))
        if X < 0.5 or X >= g.shape[1] - 0.5:
            continue
        if amp < max(6, np.median(score[abs(v) < 2]) * 1.4) and not -2 <= k <= 1:
            continue
        target = score0[j + 12] - 0.52 * max(amp, 3)
        ok = score0[j + 3 : j + 22] > target
        left = np.where(~ok[:9])[0].max(initial=-1)
        right = np.where(~ok[10:])[0].min(initial=9)
        hw = np.clip((right - left + 9) / 48, 0.14, 0.27)
        span.append((k, rid, hw, amp))
    return span


def _fit_spindles(g, tr, pol):
    """Independently refine each center, angle and thickness at a frame cut."""
    x, cy, p, t, d, top, bottom, s = tr
    levels = np.linspace(
        top + 0.09 * (bottom - top), bottom - 0.09 * (bottom - top), 23
    )
    pitch = p - d * (levels - cy)
    cx = x + t * (levels - cy)
    # Measure edge support along each rod and refine its lean.
    seed = np.arange(-6.5, 7, 1)[:, None, None, None] + s * pol * 0.19
    shift = np.arange(-0.33, 0.331, 0.055)[None, :, None, None]
    lean = np.arange(-0.095, 0.096, 0.019)[None, None, :, None]
    center = cx + (seed + shift) * pitch + lean * (levels - cy)
    mid = read(g, center, levels) * pol
    left = read(g, center - pitch * 0.39, levels) * pol
    right = read(g, center + pitch * 0.39, levels) * pol
    gap = np.minimum(mid - left, mid - right)
    edge = np.maximum(mid - left, mid - right)
    clear = (gap > 4).mean(-1)
    smooth = mid.std(-1)
    power = np.maximum(1, edge.mean(-1))
    merit = (
        clear
        + 0.26 * (edge > 10).mean(-1)
        + 0.23 * np.clip(gap / 20, 0, 1).mean(-1)
        - 0.48 * np.minimum(1, smooth / power)
        - 0.18 * abs(shift[..., 0])
        - 0.7 * abs(lean[..., 0])
    )
    if top < p:
        merit += 0.3 * (1 - np.minimum(1, smooth / power))
    for j, row in enumerate(merit):
        a, b = np.unravel_index(row.argmax(), row.shape)
        strength = row[a, b]
        r = seed[j, 0, 0, 0] + shift[0, a, 0, 0]
        if strength < 0.57 or power[j, a, b] < 9:
            continue
        if abs(r) > 2 and strength < 0.78:
            continue
        pts = center[j, a, b]
        if ((pts < 0) | (pts > g.shape[1] - 1)).mean() > 0.56:
            continue
        # Estimate width relative to local contrast.
        offsets = np.arange(-0.33, 0.34, 0.03)
        resp = read(g, pts[:, None] + pitch[:, None] * offsets, levels[:, None]) * pol
        width = (
            np.sum(resp.mean(0) > mid[j, a, b].mean() - power[j, a, b] * 0.33) * 0.03
        )
        yield r, lean[0, 0, b, 0], np.clip(width * 0.5, 0.115, 0.285), strength


def _family(g, config):
    tr, pol, dy, tilt, score = config
    x, cy, p, t, d, top, _bottom, _s = tr
    # When both frame edges cut the seat, require independent paired
    # edges on each spindle. An isolated stripe between two openings
    # is otherwise easily confused with a detail in the background.
    if top < p:
        bars = list(_fit_spindles(g, tr, pol))
    else:
        bars = [
            (r, 0, max(0.16, hw), strength) for _, r, hw, strength in posts(g, tr, pol)
        ]
    if not 4 <= len(bars) <= 11:
        return

    def X(r, y):
        return x + t * (y - cy) + r * (p - d * (y - cy))

    def poly(r, lean, hw, y0, y1):
        u = np.array([r - hw, r + hw, r + hw, r - hw])
        y = np.array([y0, y0, y1, y1])
        return np.column_stack([X(u, y) + lean * (y - cy), y])

    left = bars[0][0] - 0.64
    right = bars[-1][0] + 0.64
    q = np.linspace(left, right, 6)
    y0 = top + (tilt * q + dy) * p
    if top >= p:
        # For a double rail the first rise is inside the chair. Seek a
        # second broad boundary above it and follow the outer arc.
        u = np.linspace(-2, 2, 24)
        depth = np.arange(0.75, 1.7, 0.15)[:, None]
        row = top + p * (dy - depth + tilt * u - 0.07 * u * u)
        edge = pol * (
            sample(g, tr, u, row + p * 0.22) - sample(g, tr, u, row - p * 0.22)
        )
        strength = (edge > 5).mean(1)
        inside = sample(g, tr, u, row + p * 0.27)
        primary = sample(g, tr, u, top + p * (dy + 0.25 + tilt * u))
        coherent = abs(np.median(inside, axis=1) - np.median(primary)) < 28
        strength *= coherent
        if strength.max() > 0.62:
            y0 -= p * (depth[strength.argmax(), 0] + 0.05 * (q - q.mean()) ** 2)
    y1 = top + (0.18 + tilt * q * 0.4) * p
    caps = np.vstack(
        [np.column_stack([X(q, y0), y0]), np.column_stack([X(q, y1), y1])[::-1]]
    )
    parts = [("chair", caps)]
    for r, lean, hw, _strength in bars:
        y = max(0, top + 0.37 * tilt * r * p)
        parts.append(("chair_slat", poly(r, lean, hw, y, len(g))))
    out = []
    for role, points in parts:
        clipped = np.clip(points + 0.5, 0, g.shape[::-1])
        if abs(cv.contourArea(clipped.astype("f"))) < 1:
            return
        out.append((role, clipped))
    return float(score), out


def decode(g, segments, hypotheses):
    if not len(hypotheses):
        return
    config = choose(g, select(g, segments, hypotheses))
    if config is not None:
        result = _family(g, config)
        if result is not None:
            yield result


def propose(gray):
    """Yield (score, [(role, polygon), ...]) for a foreground chair back."""
    if min(gray.shape) < 14:
        return
    rs = lines(gray.astype("u1", copy=False))
    yield from decode(gray.astype("f"), rs, list(anchors(rs)))
