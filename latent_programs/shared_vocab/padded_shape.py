"""Measure a dark swivel chair by the pedestal, seat and pair of caster arms.

All distances are in the supplied, unpadded image. At each trial size the
spoke radius provides a scale for the other measurements. A person is neither
required nor used. The detector assumes a lighter, relatively open floor.
"""

import cv2 as cv
import numpy as np


def _read(g, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        g,
        x.reshape(len(x), -1).astype("f"),
        y.reshape(len(x), -1).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(x.shape)


def _shafts(g, w):
    """Locate a vertical ridge that stops just above a break toward the floor."""
    gap = round(0.24 * w)
    col = cv.blur(g, (max(1, round(0.09 * w)), round(0.46 * w)))
    center = col[:, gap:-gap]
    left = col[:, : -2 * gap] - center
    right = col[:, 2 * gap :] - center
    ridge = 0.7 * np.minimum(left, right) + 0.3 * np.maximum(left, right)
    floor = cv.blur(g, (round(0.34 * w), round(0.18 * w)))[:, gap:-gap]
    offset = round(0.63 * w)
    power = np.minimum(ridge[:-offset], floor[offset:] - center[:-offset])
    ok = (power == cv.dilate(power, np.ones((4, gap), "u1"))) & (power > 10)
    y, x = np.where(ok)
    order = np.argsort(-power[y, x])[:35]
    x = x[order] + gap
    y = y[order] + round(0.29 * w)
    keep = (
        (x >= 0.77 * w)
        & (x <= g.shape[1] - 0.77 * w)
        & (y >= w * 1.35)
        & (y < len(g) - 0.73 * w)
    )
    return np.column_stack([x[keep], y[keep], np.full(keep.sum(), w)])


def _pedestals(g, centers):
    """The post has open space on both sides and an opening just below it."""
    x, y, w = centers.T[:, :, None]
    t = np.linspace(0.15, 0.67, 8)
    mid, left, right = [_read(g, x + off * w, y - t * w) for off in [0, -0.255, 0.255]]
    paired = np.minimum(left - mid, right - mid)
    either = np.maximum(left - mid, right - mid)
    score = (paired > 6).mean(1) * 0.6 + (either > 10).mean(1) * 0.4
    foot = _read(g, x + w * np.linspace(-0.18, 0.18, 7), y + 0.66 * w)
    return (score >= 0.60) & ((foot - mid.mean(1, keepdims=True) > 8).mean(1) >= 0.85)


def _pads(g, c):
    """Estimate post and ground levels, then find the transverse seat edge."""
    x, y, w = c.T[:, :, None, None]
    post = _read(g, x, y - w * np.linspace(0.15, 0.7, 11)).mean((1, 2))
    floor = _read(
        g,
        x + w * np.linspace(-0.87, 0.87, 19),
        y + w * np.linspace(0.77, 1.09, 6)[:, None],
    )
    delta = floor.mean((1, 2)) - post
    roughness = np.mean(abs(np.diff(floor, axis=2)), (1, 2))
    ok = (delta > 30) & (roughness < 0.12 * delta) & (floor.std((1, 2)) < 0.27 * delta)
    if not ok.any():
        return
    x, y, w, post, delta = x[ok], y[ok], w[ok], post[ok], delta[ok]
    t = np.arange(0.56, 1.6, 0.07)
    u = np.array([-0.68, -0.52, -0.37, -0.23, 0.23, 0.37, 0.52, 0.68])
    above = _read(g, x + u * w, y - (t[:, None] + 0.19) * w)
    below = _read(g, x + u * w, y - (t[:, None] - 0.22) * w)
    bar = _read(g, x + u * w, y - (t[:, None] + 0.38) * w)
    lin = _read(g, x, y - t[:, None] * w)
    den = delta[:, None, None]
    support = (below - above) / den
    broad = (below - np.maximum(above, bar)) / den
    loc = (np.clip(support, -0.5, 1) * 0.5 + np.clip(broad, -0.4, 1) * 0.5).mean(2)
    conn = np.minimum(0, (post[:, None] - lin[:, :, 0]) / delta[:, None] + 0.22)
    val = loc + conn
    # Center flat maxima on broad cushion edges. Picking the first sample
    # can put the estimated edge several pixels below the seat.
    for j in np.where(val.max(1) > 0.39)[0]:
        yield (
            *c[ok][j],
            post[j],
            delta[j],
            np.mean(t[val[j] >= val[j].max() - 1e-5]),
            val[j].max(),
        )


def _body(g, x, y, w, post, delta, t):
    """The seat broadens from the post, then stops at each outside edge."""
    u = np.linspace(-1.25, 1.25, 41)
    v = np.arange(-0.1, 1.6, 0.1)
    l = _read(g, x + u * w, y - (t + v[:, None]) * w)
    far = _read(g, x + u * w, y - np.linspace(0.1, t - 0.15, 7)[:, None] * w)
    dark = l < post + 0.25 * delta
    ramp = (far - post) / delta
    pad = dark[1:6]
    if (
        pad[:, 6:-6].mean() < 0.68
        or pad[:, 11:-11].mean() < 0.79
        or max(pad[:, :5].mean(), pad[:, -5:].mean()) > 0.72
        or max(np.median(ramp[:, :16]), np.median(ramp[:, -16:])) < 0.54
        or np.median(abs(ramp[:, 20])) > 0.17
    ):
        return
    return dark


def _wheels(g, x, y, w, post, delta):
    """Fit an angled arm leading to a compact tip with open ground around it."""
    u = np.linspace(0.52, 1.18, 14)
    v = np.linspace(0.23, 0.87, 14)
    side = np.array([-1, 1])[:, None, None, None]
    xx = x + w * side * u[None, None, :, None]
    yy = y + w * v[None, :, None, None]
    tip = _read(g, xx, yy)
    change = (post + delta - tip) / delta
    phi = np.linspace(-0.3, 3.44, 9)
    q = _read(g, xx + w * 0.18 * np.cos(phi), yy + w * 0.18 * np.sin(phi))
    isolation = np.clip((q - tip) / delta, 0, 1).mean(3)
    z = np.linspace(0.25, 1, 8)
    arm = _read(g, x + (xx - x) * z, y + (yy - y - w * 0.18) * z)
    spoke = np.clip((post + delta - arm) / delta, 0, 1).mean(3)
    outer = _read(g, x + (xx - x) * z, y + (yy - y - w * 0.18) * z + w * 0.16)
    ridge = np.clip((outer - arm) / delta, 0, 1).mean(3)
    score = (
        0.28 * isolation
        + 0.18 * np.clip(change[..., 0], 0, 1)
        + 0.27 * spoke
        + 0.27 * ridge
    )
    j, k = np.unravel_index(score.reshape(2, -1).argmax(1), score.shape[1:])
    idx = (np.arange(2), j, k)
    if (
        score[idx].min() < 0.56
        or abs(change[..., 0][idx] - 1).max() > 0.25
        or isolation[idx].min() < 0.45
        or np.ptp(u[k]) > 0.2
        or np.ptp(v[j]) > 0.26
        or spoke[idx].min() < 0.45
        or u[k].min() < 0.61
    ):
        return
    hx = x + np.array([-1, 1]) * w * u[k]
    hy = y + w * v[j]
    # A spoke can end directly on the floor. A caster must also extend
    # downward from the elbow where it meets the spoke.
    drop = _read(g, hx[:, None], hy[:, None] + w * np.array([-0.12, 0.045]))
    if np.any(drop > post + 0.59 * delta):
        return
    return score[idx].mean(), hx, hy


def _back(g, x, top, w, post, delta):
    """Follow the higher side of the seat only with a visible upright contour."""
    u = np.linspace(0.2, 1.18, 25)
    depth = np.linspace(0, 1.7, 28)
    for direction in [-1, 1]:
        patch = _read(g, x + direction * w * u, top - depth[:, None] * w)
        filled = patch < post + 0.22 * delta
        # A dark mass on a single side must extend upwards. Stop where
        # the outer edge disappears against the background.
        supported = (filled[:, 5:12].mean(1) > 0.70) & (~filled[:, 18:23]).any(1)
        heights = np.flatnonzero(supported)
        if not len(heights) or heights[0] > 3:
            continue
        last = heights[np.where(np.r_[np.diff(heights) > 3, True])[0][0]]
        if last < 11:
            continue
        span = filled[: last + 1, 5:21]
        edge = u[5 + np.max(np.where(span, np.arange(16), 0), axis=1)]
        right = np.median(edge)
        upper = top - (depth[last] + 0.13) * w
        points = np.array(
            [
                [0.28, top],
                [0.18, top - 0.36 * w],
                [right - 0.4, upper + 0.15 * w],
                [right - 0.23, upper],
                [right, upper + 0.12 * w],
                [right, top],
            ]
        )
        points[:, 0] = x + direction * w * points[:, 0]
        return points


def _family(g, x, y, w, t, dark, hx, hy, level, delta):
    base = y - t * w
    # Map the measured dark span to a cushion with rounded corners.
    col = np.where(dark[2:7].mean(0) > 0.5)[0]
    left = x + w * (col[0] - 20) / 16
    right = x + w * (col[-1] - 20) / 16
    top = base - w * 0.1 * next(
        (i for i in range(4, 10) if dark[i, 12:29].mean() < 0.56), 9
    )
    r = 0.18 * w
    seat = np.array(
        [
            [left, top + r],
            [left + r, top],
            [right - r, top],
            [right, top + r],
            [right, base - r],
            [right - r, base],
            [left + r, base],
            [left, base - r],
        ]
    )
    post = np.array(
        [
            [x - 0.11 * w, base],
            [x + 0.11 * w, base],
            [x + 0.11 * w, y + 0.1 * w],
            [x - 0.11 * w, y + 0.1 * w],
        ]
    )
    parts = [("chair", seat), ("chair_leg", post)]
    back = _back(g, x, top, w, level, delta)
    if back is not None:
        parts.append(("chair_back", back))
    for a, b in zip(hx, hy):
        elbow = b - 0.18 * w
        s = 0.075 * w
        arm = np.array([[x, y - s], [a, elbow - s], [a, elbow + s], [x, y + s]])
        wheel = np.column_stack(
            [
                a + 0.13 * w * np.cos(np.arange(8) * np.pi / 4),
                b + 0.14 * w * np.sin(np.arange(8) * np.pi / 4),
            ]
        )
        parts.extend([("chair_leg", arm), ("caster", wheel)])
    return [(role, np.clip(poly + 0.5, 0, g.shape[::-1])) for role, poly in parts]


def propose(gray):
    """Yield newly measured swivel chairs in 160-long-side image coordinates."""
    if min(gray.shape) < 31:
        return
    g = gray.astype("f")
    c = np.vstack([_shafts(g, w) for w in [14, 19, 26, 34]])
    if not len(c):
        return
    c = c[_pedestals(g, c)]
    if not len(c):
        return
    proposals = []
    for x, y, w, post, delta, t, score in _pads(g, c):
        dark = _body(g, x, y, w, post, delta, t)
        if dark is None:
            continue
        wheels = _wheels(g, x, y, w, post, delta)
        if wheels is None:
            continue
        support, hx, hy = wheels
        parts = _family(g, x, y, w, t, dark, hx, hy, post, delta)
        proposals.append((float(score + support), parts, x, y, w))
    seen = []
    for score, parts, x, y, w in sorted(proposals, key=lambda c: -c[0]):
        if all(np.hypot(x - u, y - v) > w * 0.7 for u, v in seen):
            yield score, parts
            seen.append((x, y))
