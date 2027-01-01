"""Beds viewed from the foot, with a distinct rail and fabric crest.

Use a shared horizontal span coordinate for the two edges. The crest
determines the lower outline of the headboard. A separate growth step
follows the fabric down and out from the pillows to the visible sides.
"""

import cv2 as cv
import numpy as np


def _ridges(g):
    """Vote for sloping rows of paired edge transitions."""
    h, w = g.shape
    if min(h, w) < 58:
        return
    # Candidate broad dark strips entered from above and exited again below.
    lo = round(h * 0.12)
    hi = round(h * 0.65)
    z = cv.GaussianBlur(g.astype("f"), (5, 5), 1)
    grad = z[:-4] - z[4:]
    valid = cv.dilate(grad, np.ones((6, 1), "u1")) == grad
    field = (grad > 8) & valid
    yy, xx = np.where(field[lo:hi])
    if len(xx) < max(35, 0.36 * w):
        return
    yy += lo + 2
    offsets = np.arange(9, 30)[:, None]
    ys = np.clip(yy + offsets, 0, h - 1)
    high = z[yy - 3, xx]
    low = z[yy + 3, xx]
    lift = z[ys, xx].max(0) - low
    mask = (high - low > 13) & (lift > 21) & (z[yy + 1, xx] - low < 32)
    xx, yy = xx[mask], yy[mask]
    if len(xx) < max(32, w * 0.24):
        return
    slopes = np.arange(-4, 5) / 16
    b = np.rint(yy[None, :] - slopes[:, None] * (xx - w * 0.5)).astype(int)
    idx = np.arange(len(slopes))[:, None]
    valid = (b > 0) & (b < h)
    accum = np.bincount((b + h * idx)[valid], minlength=h * len(slopes)).reshape(
        len(slopes), h
    )
    votes = cv.boxFilter(accum.astype("f"), -1, (5, 1), normalize=False)
    hits = np.argwhere(
        (votes > max(25, 0.24 * w)) & (votes == cv.dilate(votes, np.ones((3, 9), "u1")))
    )
    for j, k in hits[np.argsort(-votes[tuple(hits.T)])[:5]]:
        u = np.unique(xx[abs(b[j] - k) <= 2])
        segs = np.split(u, np.where(np.diff(u) > max(5, w * 0.06))[0] + 1)
        for s in segs:
            if len(s) < max(22, 0.24 * w) or s[-1] - s[0] < max(32, 0.31 * w):
                continue
            if len(s) / (s[-1] - s[0]) < 0.67:
                continue
            x, r = float(s[0]), float(s[-1])
            y = k + slopes[j] * (x - w * 0.5)
            e = k + slopes[j] * (r - w * 0.5)
            if (
                min(y, e) < 0.075 * h
                or max(y, e) > 0.67 * h
                or max(y, e) + 0.42 * (r - x) > h
            ):
                continue
            yield x, y, r, e


def _mesh(g, s):
    x, y, r, b = s
    a = (r - x) / 80
    skew = (b - y) / 80
    to = np.array([[a, 0, x - 8 * a], [skew, a, y - 8 * skew - 21 * a]])
    return cv.warpAffine(
        g,
        to,
        (96, 94),
        flags=cv.INTER_LINEAR + cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REPLICATE,
    )


def _fit(g, s):
    x, y, r, b = s
    h, w = g.shape
    span = r - x
    if not 0.4 * w <= span <= 0.91 * w or max(y, b) > min(0.5 * h, h - 0.65 * span):
        return
    m = _mesh(g, s).astype("f")
    wall = m[5:17, 13:83].std()
    if wall > 30 or m[24:28, 12:84].std() > 32:
        return

    # At least one post should have sustained contrast on its exposed side.
    def post(strip):
        diff = strip[22:37, :13] - strip[22:37, 4:17]
        support = diff.mean(0)
        return (
            (support + np.minimum(support, np.percentile(diff, 20, axis=0))) / 2
        ).max()

    if max(post(m), post(m[:, ::-1])) < 10:
        return
    # Look for a slightly curved, continuous crest below the rail.
    rail = m[24:28, 13:83].mean(0)
    field = m[30:56, 13:83]
    target = field.mean() - rail.mean()
    rise = m[28:52, 13:83] - rail[None, :] > max(15, 0.45 * target)
    line = np.where(rise.any(0), np.argmax(rise, 0), 24) + 7
    depth = np.median(line)
    if depth < 10:
        return
    pts = np.clip(21 + line[4:-4], 30, 51)
    cols = np.arange(17, 79)
    row = m[pts + 4, cols]
    if row.std() > 48 or np.abs(np.diff(pts)).mean() > 1.5:
        return
    slope = np.polyfit(cols, pts, 1)
    if (pts - np.polyval(slope, cols)).std() < 0.6:
        return
    contrast = row - m[pts - 3, cols]
    diff = contrast.mean()
    if diff < 55 or contrast.std() > diff * 0.51:
        return
    # A broad band below a smooth, open wall projects either side of the
    # mattress. If a post is cropped demand an especially clear crest.
    over = np.median(m[11:19, 13:83]) - np.median(m[24:28, 13:83])
    if over < 15 or m[55:80, 23:73].mean() < field.mean() - 12:
        return
    if wall > 16 and not (
        min(x, w - 1 - r) < 3 and diff > 110 and contrast.std() < 20 and over > 45
    ):
        return
    sides = [m[32:55, 4:20].std(), m[32:55, -20:-4].std()]
    if max(sides) < 25 or min(sides) < 12:
        return
    crest = np.array([np.median(t) for t in np.array_split(line, 7)])

    def pt(u, v):
        return x + u * span / 80, y + u * (b - y) / 80 + v * span / 80

    board = np.array(
        [
            [x, y],
            [r, b],
            pt(80, crest[-1]),
            *[pt(j * 10, crest[j - 1]) for j in range(7, 0, -1)],
            pt(0, crest[0]),
        ]
    )
    # Restrict region growth to a widening wedge beneath the measured rail.
    yy, xx = np.indices(g.shape)
    off = (yy - y - (b - y) * (xx - x) / span) / span
    level = np.median(rail) + 0.37 * diff
    spread = np.maximum(0, off - 0.24) * span * 1.55
    support = (
        (off >= (depth - 1) / 80)
        & (off < 1.33)
        & (xx >= x - spread)
        & (xx <= r + spread)
    )
    hit = (cv.GaussianBlur(g, (7, 7), 1.8) > level) & support
    d = max(3, int(0.11 * span))
    mask = cv.morphologyEx(hit.astype("u1"), cv.MORPH_CLOSE, np.ones((d, d), "u1"))
    regions = cv.connectedComponents(mask)[1]
    ref = regions[
        (off > 0.34) & (off < 0.6) & (xx > x + 0.22 * span) & (xx < r - 0.22 * span)
    ]
    if len(ref) < 2 or np.mean(ref != 0) < 0.28:
        return
    pixels = regions == np.bincount(ref[ref > 0]).argmax()
    points = np.argwhere(pixels)[:, ::-1]
    if np.ptp(points[:, 0]) > 2 * span or np.ptp(points[:, 1]) < 0.35 * span:
        return
    hull = cv.convexHull(points.astype("f"))
    for tol in np.arange(0.03, 0.13, 0.01):
        q = cv.approxPolyDP(hull, tol * span, True).reshape(-1, 2)
        if len(q) <= 10:
            break
    if not 3 <= len(q) <= 12 or cv.contourArea(q) < 0.45 * span**2:
        return
    parts = [("bed", q), ("headboard", board)]
    # Separate pillows only with a localized central crease and a second
    # horizontal edge below the crest. A continuous bedspread can lack both.
    start = round(depth) + 22
    sigma = m[start : start + 16, :].mean(0)
    band = cv.GaussianBlur(sigma[None, :], (7, 1), 1.5)[0]
    strength = abs(band[8:-8] - 0.5 * (band[:-16] + band[16:]))
    seam = strength[28:53].argmax() + 28
    delta = np.abs(np.diff(m, axis=0))
    gap = delta[start + 11 : start + 28, 15:80].mean(1)
    stop = gap.argmax() + start + 11 - 21
    # A post or another object may hide a corner. Retain a pair only
    # inside an uninterrupted crest spanning most of the central field.
    visible = np.flatnonzero(crest + 3 < stop)
    if (
        strength[seam] > 8
        and gap.max() > 7
        and len(visible) >= 5
        and np.all(np.diff(visible) == 1)
    ):
        left = 3 + 10 * visible[0]
        right = 77 - 10 * (6 - visible[-1])
        if left + 14 < seam < right - 14:
            for first, last in [(left, seam - 1), (seam + 1, right)]:
                pilot = [
                    pt(u, np.interp(u, np.arange(10, 80, 10), crest))
                    for u in np.linspace(first, last, 4)
                ]
                pilot += [pt(last, stop), pt(first, stop)]
                parts.append(("pillow", np.array(pilot)))
    front = _footboard(g, q)
    if front is not None:
        parts.append(("footboard", front))
    return float(diff / (12 + contrast.std())), [
        (role, np.clip(poly, 0, [w, h])) for role, poly in parts
    ]


def _footboard(g, q):
    """A straight mattress edge can meet a second rail with its own base."""
    low = q[:, 1].max()
    bottom = q[q[:, 1] > low - 4]
    if len(bottom) < 2:
        return
    left, right = round(bottom[:, 0].min()), round(bottom[:, 0].max())
    width = right - left
    top = round(low)
    if width < max(16, 0.70 * np.ptp(q[:, 0])) or top + max(8, 0.2 * width) >= len(g):
        return
    data = g[:, left + 4 : right - 4].astype("f")
    cap = data[top - 6 : top - 2].mean(0)
    lower = data[top + 3 : top + 8].mean(0)
    if np.mean(cap - lower > 30) < 0.79:
        return
    strip = data[top + 4 : top + round(0.5 * width)]
    changes = np.flatnonzero(
        (strip.std(1) > 28) | (abs(strip.mean(1) - lower.mean()) > 25)
    )
    if not len(changes) or changes[0] < 0.13 * width:
        return
    base = top + 4 + changes[0]
    return np.array([[left, top], [right, top], [right, base], [left, base]], float)


def propose(gray):
    """Retain one coherent family from possibly overlapping ridge votes."""
    choices = [out for seed in _ridges(gray) if (out := _fit(gray, seed)) is not None]
    if choices:
        yield max(choices, key=lambda it: it[0])
