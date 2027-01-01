"""Locate keyboard arrays by matching staggered key rows within a casing.

Only geometry and relative gray contrast are used. All lengths after keypoint
detection are measured in key pitches. A keyboard's outline is the proposal,
rather than a set of individual key labels inferred from aliased gray details.
"""

import cv2 as cv
import numpy as np

from .seat_shape import read


def spots(g, sigma):
    img = cv.GaussianBlur(g, (0, 0), sigma)
    # Peak and trough strength combines local contrast with curvature.
    step = round(sigma * 2.6)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * step + 1,) * 2)
    dog = img - cv.GaussianBlur(img, (0, 0), sigma * 1.5)
    h = cv.Sobel(img, cv.CV_32F, 2, 0)
    v = cv.Sobel(img, cv.CV_32F, 0, 2)
    # Bound pair enumeration on highly textured inputs.
    for pol in (1, -1):
        score = (dog - 0.09 * sigma**2 * (h + v)) * pol
        good = (score > 4) & (score == cv.dilate(score, kernel))
        y, x = np.where(good)
        z = score[y, x]
        if len(z) > 210:
            sel = np.argpartition(-z, 210)[:210]
            x, y, z = x[sel], y[sel], z[sel]
        yield pol, np.stack([x, y], 1), z, dog * pol


def chords(g):
    """Trace six regularly spaced peaks of either polarity, checking each gap."""
    for sig in [0.65, 1.25, 2.2]:
        for pol, xy, s, dog in spots(g, sig):
            # endpoint pairs
            d2 = (xy[:, 0, None] - xy[:, 0]) ** 2 + (xy[:, 1, None] - xy[:, 1]) ** 2
            j, k = np.where(
                np.triu(
                    (d2 > max(12, 5 * 3.1 * sig) ** 2) & (d2 < (5 * 7.2 * sig) ** 2), 1
                )
            )
            if not len(j):
                continue
            x, y = xy[j].T
            u, v = ((xy[k] - xy[j]) / 5).T
            t = np.arange(1, 5)
            response = read(
                dog, x[:, None] + u[:, None] * t, y[:, None] + v[:, None] * t
            )
            keep = (
                response > np.maximum(1.8, np.minimum(s[j], s[k]) * 0.18)[:, None]
            ).all(1)
            if not keep.any():
                continue
            x, y, u, v = [z[keep] for z in (x, y, u, v)]
            t = np.arange(6)
            X = x[:, None] + u[:, None] * t
            Y = y[:, None] + v[:, None] * t
            core = read(g, X, Y)
            cross = read(g, X + 0.5 * u[:, None], Y + 0.5 * v[:, None])
            gap = (core[:, :-1] - cross[:, :-1]) * pol
            gap2 = (core[:, 1:] - cross[:, :-1]) * pol
            ok = (np.minimum(gap, gap2) > 3).sum(1) >= 4
            for i in np.flatnonzero(ok):
                yield x[i], y[i], u[i], v[i], pol


def bands(g):
    """Allow a quarter-key stagger between rows and test multiple row spacings."""
    c = np.array(list(chords(g)))
    # Dense textures can produce thousands of overlapping seeds. Retain a
    # bounded, evenly spaced sample before rectifying each candidate strip.
    if len(c) > 640:
        c = c[np.linspace(0, len(c) - 1, 640, dtype=int)]
    if len(c) == 0:
        return []
    x, y, u, v, p0 = c.T[:, :, None, None]
    t = np.arange(-1, 6.01, 0.25)
    z = np.arange(-4, 4.01, 0.2)[None, :, None]
    xx = x + t * u - z * v
    yy = y + t * v + z * u
    q = read(g, xx, yy) * p0
    mid = q[:, 4:-4, 2:-2]
    gap = np.maximum(q[:, 4:-4, :-4], q[:, 4:-4, 4:])
    up = np.minimum(q[:, :-8, 2:-2], q[:, 1:-7, 2:-2])
    down = np.minimum(q[:, 8:, 2:-2], q[:, 7:-1, 2:-2])
    cross = np.maximum(up, down)
    score = np.minimum(mid - gap, mid - cross)
    phase = score[:, :, :24].reshape(*score.shape[:2], 6, 4)
    conf = np.maximum(0, np.minimum(1, phase / 6)).mean(2)
    fine = conf.argmax(2)
    peak = conf.max(2)
    # Require three rows at a common transverse pitch. Index 16 is the seed.
    center = np.arange(6, 27)[:, None]
    pitch = np.arange(4, 11)[None, :]
    choices = center + pitch * np.arange(-1, 2)[:, None, None]
    choices = choices.reshape(3, -1)
    valid = choices[
        :,
        (choices.min(0) >= 0) & (choices.max(0) < 33) & (abs(choices - 16).min(0) <= 1),
    ]
    val = peak[:, valid]
    coef = 0.55 * val.min(1) + 0.45 * val.mean(1)
    k = coef.argmax(1)
    best = coef.max(1)
    return [
        (best[j], *c[j], valid[:, k[j]] - 16, fine[j, valid[:, k[j]]] - 2)
        for j in np.flatnonzero(best >= 0.61)
    ]


def key_contrast(g, rows):
    """Verify each key against its surroundings, including the diagonals."""
    if not rows:
        return []
    _Q, x, y, u, v, pol, level, phase = [np.array(q) for q in zip(*rows)]
    t = np.arange(6) + phase[:, :, None] * 0.25
    z = level[:, :, None] * 0.2
    h = 0.1 * (level[:, 1] - level[:, 0])
    sign = pol[:, None, None]
    X = x[:, None, None] + t * u[:, None, None] - z * v[:, None, None]
    Y = y[:, None, None] + t * v[:, None, None] + z * u[:, None, None]
    mid = read(g, X, Y) * sign
    total = []
    for a, b in [
        (1, 0),
        (-1, 0),
        (0, -1),
        (0, 1),
        (0.8, 0.8),
        (-0.8, 0.8),
        (0.8, -0.8),
        (-0.8, -0.8),
    ]:
        dx = 0.5 * a * u - h * b * v
        dy = 0.5 * a * v + h * b * u
        gap = read(g, X + dx[:, None, None], Y + dy[:, None, None]) * sign
        total.append(mid - gap)
    delta = np.stack(total)
    support = (delta > 3).mean(0)
    rowscore = np.minimum(1, np.maximum(0, (support - 0.5) * 2)).mean(2)
    score = rowscore.mean(1) * 0.8 + rowscore.min(1) * 0.2
    return [(s, row) for s, row in zip(score, rows) if s > 0.63]


def groups(g, ps):
    """Link patches that agree in pitch, row direction, polarity and position."""
    a = key_contrast(g, ps)
    if not a:
        return
    rows = [r for s, r in a]
    quality = np.array([s for s, r in a])
    _Q, x, y, u, v, pol, level, _phase = [np.array(q) for q in zip(*rows)]
    pitch = np.hypot(u, v)
    x = x + 2.5 * u - v * level[:, 1] * 0.2
    y = y + 2.5 * v + u * level[:, 1] * 0.2
    orient = (u[:, None] * v - v[:, None] * u) / (pitch[:, None] * pitch)
    same = (abs(orient) < 0.12) & (np.abs(1 - pitch[:, None] / pitch) < 0.17)
    dx = x - x[:, None]
    dy = y - y[:, None]
    t = (dx * u[:, None] + dy * v[:, None]) / pitch[:, None] ** 2
    z = (dy * u[:, None] - dx * v[:, None]) / pitch[:, None] ** 2
    same &= (abs(t) < 10) & (abs(z) < 2.3) & (pol[:, None] == pol)
    for j in np.flatnonzero((same.sum(1) >= 3) & (quality > 0.74)):
        idx = same[j]
        s = quality[idx].mean()
        w = np.ptp(t[j, idx])
        if w < 2.5:
            continue
        yield s, idx.sum(), w, rows[j], np.stack([t[j, idx], z[j, idx]], 1)


def candidates(g, ps):
    """Find desk-facing key groups with long, approximately parallel borders."""
    for s, n, w, r, p1 in groups(g, ps):
        _q, x, y, u, v, _pol, z, _f = r
        pitch = np.hypot(u, v)
        if abs(v) > 0.8 * abs(u) or pitch < 3.5 or w > 16 or z[1] - z[0] > 6:
            continue
        t = 2.5 + (p1[:, 0].max() + p1[:, 0].min()) * 0.5
        h = z[1] * 0.2 + np.median(p1[:, 1])
        cx = x + t * u - h * v
        cy = y + t * v + h * u
        span = max(12, min(21, w + 8))
        # Score the long edges separately to permit perspective convergence.
        p = np.linspace(-span * 0.38, span * 0.38, 36)
        d, a = np.array(
            np.meshgrid(np.arange(1.65, 4.11, 0.15), np.linspace(-0.12, 0.12, 7))
        ).reshape(2, -1, 1)
        fit = []
        for side in [-1, 1]:
            b = side * d + a * p
            X = cx + u * p - v * b
            Y = cy + v * p + u * b
            within = (X > 0) & (X < g.shape[1] - 1) & (Y > 0) & (Y < g.shape[0] - 1)
            clip = ~within
            edge = read(g, X + v * 0.22, Y - u * 0.22) - read(
                g, X - v * 0.22, Y + u * 0.22
            )
            evidence = np.maximum(
                ((edge > 4) & within).mean(1), ((edge < -4) & within).mean(1)
            )
            valid = evidence + 0.55 * clip.mean(1)
            # prefer a near edge
            k = (valid - 0.03 * d[:, 0]).argmax()
            fit.append((valid[k], d[k, 0], a[k, 0], clip[k].mean()))
        t = np.array([-0.5, 0.5]) * span
        pts = []
        for side, (val, depth, ang, clipped) in zip([-1, 1], fit):
            b = side * depth + ang * t
            pts.append(np.stack([cx + u * t - v * b, cy + v * t + u * b], 1))
        box = np.concatenate([pts[0], pts[1][::-1]])
        vals = np.array(fit)
        score = vals[:, 0].mean() * 0.7 + vals[:, 0].min() * 0.3
        if score < 0.82 or (max(vals[:, 0]) < 0.95 and s < 0.85):
            continue
        if not 3.5 <= vals[:, 1].sum() <= 7 or max(vals[:, 3]) > 0.6:
            continue
        # Break ties in favor of complete boards over a numeric keypad.
        quality = 0.55 * score + 0.28 * s + 0.09 * min(1, n / 10) + 0.08 * span / 21
        yield quality, box


def propose(gray):
    """Yield at most one casing per group, in the original coordinate frame."""
    g = gray.astype("f")
    if min(g.shape) < 12:
        return
    options = list(candidates(g, bands(g)))
    seen = []
    frame = np.array([[0, 0], [g.shape[1], 0], g.shape[::-1], [0, g.shape[0]]], "f")
    for score, box in sorted(options, key=lambda o: -o[0]):
        area, q = cv.intersectConvexConvex(box.astype("f"), frame)
        if area <= 0 or q is None:
            continue
        if any(
            cv.intersectConvexConvex(q, old)[0] > 0.35 * min(area, old_area)
            for old_area, old in seen
        ):
            continue
        seen.append((area, q))
        yield float(score), [("keyboard", q.reshape(-1, 2).clip([0, 0], g.shape[::-1]))]


def upright(q):
    u = np.roll(q, -1, axis=0) - q
    j = np.linalg.norm(u, axis=1).argmax()
    angle = np.arctan2(u[j, 1], u[j, 0])
    a = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    if a[0, 0] < 0:
        a = -a
    r = q @ a.T
    x, y = r.min(0)
    w, h = np.ptp(r, axis=0)
    return a, x, y, w, h


def rhythm(g, a, x, y, w, h):
    """Measure periodicity in each direction of the normalized key field.

    Horizontal phase should change as staggered rows begin. Parallel bars
    and fences tend to retain phase or continue beyond the long edges.
    """
    t = np.arange(192) / 192
    z = np.arange(-24, 72)[:, None] / 48
    xx = x + w * t
    yy = y + h * z
    X = xx * a[0, 0] + yy * a[1, 0]
    Y = xx * a[0, 1] + yy * a[1, 1]
    im = cv.remap(
        g.astype("f"),
        X.astype("f"),
        Y.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    hp = im - cv.GaussianBlur(im, (0, 0), 4, sigmaY=3)
    d = hp[:, 12:-12]
    amp = max(1.0, float(d[24:72].std()))
    F = np.fft.rfft(d * np.hanning(d.shape[1]), n=384, axis=1) / d.shape[1]
    k = np.argmax(np.mean(abs(F[24:72, 17:44]), axis=0)) + 17
    u = F[:, k]
    mid = u[24:72]
    power = max(1e-6, abs(mid).mean())
    ratio = abs(u[np.r_[0:20, 76:96]]).mean() / power
    phase = abs(np.sum(mid)) / (power * len(mid))
    contrast = hp[:, 12:-12].mean(1)
    v = abs(np.fft.rfft(contrast[24:72], n=192))[11:29].max() / 48
    # coherence ratios and relative periodic amplitude
    return k, power / amp, ratio, phase, v / amp


def verify(gray, q):
    """Return a supported casing or None. Keep the proposal stage independent."""
    q = np.asarray(q, dtype=float)
    if len(q) < 3 or cv.contourArea(q.astype("f")) < 1:
        return None
    a, x, y, w, h = upright(q)
    k, horizontal, ratio, phase, vertical = rhythm(gray, a, x, y, w, h)
    if (
        horizontal < 0.10
        or vertical < 0.10
        or phase > 0.5
        or ratio > 0.5
        or phase + ratio > 0.65
    ):
        return None
    # Two frequency bins span a key cycle given the padded row transform.
    # Avoid extending a full-width board or one cropped at the frame.
    pitch = 2 * w / k
    if (
        k >= 36
        or len(q) != 4
        or np.any(q < 1)
        or np.any(q > np.asarray(gray.shape[::-1]) - 1)
    ):
        return q
    g = gray.astype("f")

    # Look beyond the key field for the terminating edge of the chassis.
    def expansion(origin, normal, tangent, span, limit):
        d = np.arange(0, limit, 0.4)[:, None]
        t = np.linspace(0.1, 0.9, 36)
        X = origin[0] + normal[0] * d + tangent[0] * span * t
        Y = origin[1] + normal[1] * d + tangent[1] * span * t
        ux, uy = normal * max(1, pitch * 0.25)
        grad = read(g, X + ux, Y + uy) - read(g, X - ux, Y - uy)
        response = np.maximum((grad > 4).mean(1), (grad < -4).mean(1))
        idx = (response + 0.18 * d[:, 0] / limit).argmax()
        return d[idx, 0] if response[idx] > 0.72 else 0

    l = expansion([x, y] @ a, -a[0], a[1], h, w * 0.42)
    r = expansion([x + w, y] @ a, a[0], a[1], h, w * 0.5)
    t = expansion([x, y] @ a, -a[1], a[0], w, h * 0.38)
    b = expansion([x, y + h] @ a, a[1], a[0], w, h * 0.38)
    if max(l, r) < 0.2 * w:
        return q
    extended = (
        np.array(
            [
                [x - l, y - t],
                [x + w + r, y - t],
                [x + w + r, y + h + b],
                [x - l, y + h + b],
            ]
        )
        @ a
    )

    if np.any(extended < 0) or np.any(extended > gray.shape[::-1]):
        return q
    return extended
