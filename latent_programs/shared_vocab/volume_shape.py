"""Upright individual spines in front of a recessed shelf.

Use the raw horizontal edge proposals from the shelf search. All four
sides of every volume must be observed, including the second volume
needed for local confirmation. Never fill gaps with an inferred pitch.
"""

from itertools import pairwise

import cv2 as cv
import numpy as np

from .spine_shape import _regions


def _band(g, x, y, h):
    """Irregular vertical edges over a smooth ledge with a recess above."""
    z = g[y - h + 1 : y + 1, x - 9 : x + 9]
    v = np.diff(z, axis=1)
    mean = v.mean(0)
    m = abs(mean)
    turn = np.sum((mean[:-1] * mean[1:] < 0) & (np.maximum(m[:-1], m[1:]) > 10))
    if turn < 4 or m.mean() < 0.54 * (abs(v).mean() + 1):
        return
    # Suppress periodic rails and grilles.
    per = max(np.dot(mean[i:], mean[:-i]) for i in range(2, 9)) / (1 + np.sum(m * m))
    if per > 0.54:
        return
    t = abs(np.diff(z, axis=0))
    ratio = m.clip(0, 30).mean() / (t.clip(0, 35).mean() + 1)
    if ratio < 1 or not 2.5 < t.mean() < 14:
        return
    cut = np.diff(g[y - 2 : y + 5, x - 9 : x + 9], axis=0)
    step = cut.mean(1)
    supp = (cut * np.sign(step[:, None]) > 5).mean(1).max()
    plank = abs(np.diff(g[y + 1 : y + 5, x - 9 : x + 9], axis=1)).mean(1).min()
    recess = g[max(0, y - h - 4) : y - h + 2, x - 9 : x + 9]
    dark = recess.mean(1).min()
    shadow = z.mean() - dark
    std = np.std(z.mean(0))
    if (
        supp <= 0.5
        or plank > 12
        or dark > 85
        or not 3 < shadow < 95
        or not 13 < std < 53
    ):
        return
    return (x, y, h, dark, turn, std, ratio)


def _pairs(g, seeds):
    """Check vertically adjacent shelves before measuring any one spine."""
    bands = []
    for _, x, y, h in seeds:
        row = _band(g, int(x), int(y), int(h))
        if row is None:
            continue
        x, y, h, dark, turn, std, ratio = row
        for u, v, t, other_dark, other_turns, spread, other_ratio in bands:
            if abs(x - u) > 10 or not h <= y - v <= 2.6 * h + 4:
                continue
            if (
                dark + other_dark > 128
                or (turn + other_turns < 14 and abs(x - u) > 5)
                or std + spread < 36
                or ratio + other_ratio < 2.8
            ):
                continue
            yield (u, v, t)
            yield (x, y, h)
        bands.append(row)


def _seams(dx):
    # Non-maxima suppression along a monotonically rising or falling contour.
    v = dx.mean(0)
    q = abs(v)
    for j in range(1, len(v) - 1):
        if (
            q[j] < 14
            or v[j] * v[j - 1] > 0
            and q[j] < q[j - 1]
            or v[j] * v[j + 1] > 0
            and q[j] <= q[j + 1]
        ):
            continue
        if (dx[:, j] * np.sign(v[j]) > 5).mean() < 0.58:
            continue
        weights = np.maximum(v[j - 1 : j + 2] * np.sign(v[j]), 0)
        bias = (weights[2] - weights[0]) / weights.sum()
        yield j + 1 + bias, v[j]


def _lean(z, seam, sign, roof, bot):
    # Follow the edge down the book. Center each horizontal cut using
    # gradients consistent with this side of the spine.
    k = round(seam)
    left = max(k - 2, 0)
    dx = np.diff(z[roof:bot, left : k + 2], axis=1)
    w = (dx * np.sign(sign)).clip(0, 80)
    x = np.arange(left + 1, left + w.shape[1] + 1) - seam
    t = np.linspace(-0.5, 0.5, len(w))
    strength = w.sum(1)
    offset = w @ x / np.maximum(1, strength)
    active = strength > 10
    if active.sum() < 0.50 * len(w):
        return
    t = t[active]
    d = offset[active]
    slope = (t - t.mean()) @ d / ((t - t.mean()) @ t + 0.1)
    return slope


def _individuals(g, x, y, h):
    lo = max(x - 14, 0)
    z = g[:, lo : x + 14]
    dx = np.diff(z[y - h + 1 : y + 1], axis=1)
    for (left, a), (right, b) in pairwise(_seams(dx)):
        width = right - left
        if not 1.5 < width < 0.55 * h or a * b > 0:
            continue
        l, r = round(left), round(right)
        spine = z[:, l:r].mean(1)
        # Independent end cuts on this strip, including staggered tops.
        gap = abs(np.diff(spine))
        start = max(0, y - h - h // 2)
        end = y - h + 3
        roof = start + gap[start:end].argmax() + 1
        bot = y - 2 + gap[y - 3 : y + 3].argmax()
        # Use the weakest observed boundary as the confidence floor.
        score = float(min(abs(a), abs(b), gap[roof - 1], gap[bot - 1]))
        if score <= 32 or not max(7, 2.5 * width) <= bot - roof < 7.5 * width:
            continue
        sl = _lean(z, left, a, roof, bot)
        sr = _lean(z, right, b, roof, bot)
        if sl is None or sr is None or abs(sl - sr) > 2:
            continue
        lean = (sl + sr) * 0.25
        if abs(lean) < 0.16:
            lean = 0.0
        yield (
            score,
            np.array(
                [
                    (left + lo - lean, roof),
                    (right + lo - lean, roof),
                    (right + lo + lean, bot),
                    (left + lo + lean, bot),
                ]
            ),
        )


def _neighbors(q, w):
    # Independent caps, feet and side seams, on a shared support.
    return (
        abs(q[:, 0].mean() - w[:, 0].mean()) < 10
        and abs(q[2, 1] - w[2, 1]) <= 2
        and abs(q[0, 1] - w[0, 1]) <= 3
    )


def _volumes(g, seeds):
    kept = []
    for x, y, h in sorted(set(_pairs(g, seeds))):
        candidates = list(_individuals(g, x, y, h))
        for score, q in candidates:
            if not any(_neighbors(q, w) for _, w in candidates if q is not w):
                continue
            if any(np.linalg.norm(q.mean(0) - w.mean(0)) < 1.5 for w in kept):
                continue
            kept.append(q)
            yield score, [("book", q)]


def propose(gray):
    """Yield one independently editable book at a time on the 160-pixel grid."""
    if min(gray.shape) < 24:
        return
    g = gray.astype("f")
    yield from _volumes(g, _regions(g))


RULE = "repeated bounded upright volumes with independent surface changes"


def _bands(rgb):
    """Find sustained material changes with variation in two opponent channels."""
    rgb = rgb.astype("f")
    q = np.stack([rgb[:, :, 0] - rgb[:, :, 1], rgb[:, :, 1] - rgb[:, :, 2]], 2)
    luminance = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    a = np.concatenate([q, luminance[:, :, None]], 2)
    diff = np.diff(a, axis=1, prepend=a[:, :1])
    mag = abs(diff[:, :, :2]).sum(2)
    tv = abs(np.diff(q, axis=0, prepend=q[:1])).sum(2)
    tvl = abs(np.diff(luminance, axis=0, prepend=luminance[:1]))
    out = []
    for h, w in [(5, 14), (9, 21), (15, 27), (24, 42)]:
        if h + 8 >= len(luminance) or w + 1 >= luminance.shape[1]:
            continue
        c = cv.blur(diff, (1, h))
        ch = abs(c[:, :, :2]).sum(2)
        t = cv.blur(np.minimum(mag, 45), (w, h))
        m = cv.blur(np.minimum(ch, 45), (w, 1))
        v = cv.blur(np.minimum(tv, 50), (w, h))
        hm = cv.blur(np.minimum(abs(c[:, :, 2]), 45), (w, 1))
        ve = cv.blur(np.minimum(tvl, 60), (w, h))
        # horizontal diversity, vertical coherence, luminance boundaries
        merit = (
            m
            * np.minimum(1, m / (t + 0.5))
            * np.minimum(1, m / (v + 4))
            * np.minimum(1, (hm + 6) / (ve + 6))
            * np.minimum(1, (hm + 4) / 10)
        )
        u = cv.blur(c[:, :, 0] ** 2, (w, 1))
        v = cv.blur(c[:, :, 1] ** 2, (w, 1))
        w0 = cv.blur(c[:, :, 1] * c[:, :, 0], (w, 1))
        balance = (np.maximum(0, u * v - w0 * w0) ** 0.5) / (u + v + 24)
        merit = merit * (0.25 + balance) * 2
        merit[: h // 2 + 1] = 0
        merit[-(h // 2 + 1) :] = 0
        merit[:, : w // 2] = 0
        merit[:, -(w // 2 + 1) :] = 0
        jj, ii = np.where(
            (merit > 14) & (merit == cv.dilate(merit, np.ones((h + 2, w), "u1")))
        )
        for j, i in zip(jj, ii):
            out.append([merit[j, i], i, j, w, h])
    return sorted(out, reverse=True)[:100]


def _feat(im, v):
    """Measure upright support, opposing horizontal cuts and surface relief."""
    v = np.array(v)
    out = []
    clr = im.astype("f")
    xg = np.concatenate([clr.mean(2)[:, :, None], np.diff(clr, axis=2)], 2)
    for w, h in [(14, 5), (21, 9), (27, 15), (42, 24)]:
        part = v[(v[:, 4] == h) & (v[:, 0] > 14)]
        if not len(part):
            continue
        x, y = part[:, 1:3].astype(int).T
        z = xg[
            np.clip(
                y[:, None, None]
                + np.arange(-h // 2, h - h // 2 - 1)[None, :, None]
                + 1,
                0,
                len(im) - 1,
            ),
            x[:, None, None] + np.arange(w) - w // 2,
        ]
        # directional edge fields
        dx = np.diff(z, axis=2)
        dy = np.diff(z, axis=1)
        prof = dx.mean(1)
        mag = np.abs(prof)
        mean = mag.sum(2)
        scale = mean.mean(1)
        limit = np.minimum(60, mean).mean(1)
        xx = np.abs(dx).sum(3)
        yy = np.abs(dy).sum(3)
        vr = np.minimum(60, yy).mean((1, 2))
        ratio = limit / (vr + 5)
        cons = scale / (xx.mean((1, 2)) + 0.05)
        # continuous edges over the height of each profile
        support = np.sum(dx * np.sign(prof[:, None]), axis=3)
        high = ((support > 15).mean(1) > 0.72).mean(1)
        lum = ((dx[:, :, :, 0] * np.sign(prof[:, None, :, 0]) > 8).mean(1) > 0.72).mean(
            1
        )
        alts = (np.sum(prof[:, 1:] * prof[:, :-1], 2) < 0).mean(1)
        # rough shared horizontal support with repetitive spacing
        topbot = xg[
            np.clip(
                y[:, None, None] + np.arange(-2 * h, 2 * h + 2)[None, :, None],
                0,
                len(im) - 1,
            ),
            x[:, None, None] + np.arange(w) - w // 2,
        ]
        b = np.diff(topbot, axis=1)
        signed = b[:, :, :, 0] * np.sign(b[:, :, :, 0].mean(2))[:, :, None]
        step = (signed > 12).mean(2)
        top = np.max(step[:, : 2 * h - h // 2], 1)
        bot = np.max(step[:, 2 * h + h // 2 :], 1)
        offs = (np.abs(np.diff(topbot, axis=2)).sum(3)).clip(0, 60).mean(2)
        mnt = offs[:, : 2 * h - h // 2].min(1)
        mnb = offs[:, 2 * h + h // 2 :].min(1)
        out.extend(
            np.column_stack(
                [
                    part,
                    scale,
                    limit,
                    vr,
                    ratio,
                    cons,
                    high,
                    lum,
                    alts,
                    top,
                    bot,
                    mnt,
                    mnb,
                ]
            )
        )
    return np.asarray(out, dtype="f").reshape(-1, 17)


def _confidence(arr):
    s, h, limit, ratio, cons, high, lum, t, b, u, v = arr.T[
        [0, 4, 6, 8, 9, 10, 11, 13, 14, 15, 16]
    ]
    return (
        np.sqrt(h)
        * ratio
        * cons
        * np.sqrt(s)
        * np.sqrt(limit)
        * np.sqrt((high + 0.25) * (lum + 0.25))
        * (0.35 + t)
        * (0.35 + b)
        * (25 / (15 + np.maximum(u, v))) ** 0.65
    )


def _linked(v):
    """Only independent bands of comparable length can confirm a shelf."""
    q = _confidence(v)
    select = np.where(
        (q > 75)
        & (v[:, 9] > 0.75)
        & (v[:, 8] > 1.2)
        & (v[:, 7] > 5)
        & (v[:, 12] > 0.23)
        & (v[:, 12] < 0.9)
    )[0]
    out = []
    for j in select:
        x, y, w, h = v[j, 1:5]
        for k in select:
            u, b, a, length = v[k, 1:5]
            if (
                b <= y
                or abs(x - u) > 0.7 * max(w, a)
                or max(h, length) > 2.0 * min(h, length)
                or b - y < 1.08 * (h + length) * 0.5
                or b - y > 2 * (h + length)
            ):
                continue
            out.append((float(np.sqrt(q[j] * q[k])), j, k))
    return sorted(out, reverse=True)[:100]


def _metrics(v, x, y, w, h):
    """Look for irregular changes between spines, rejecting repeated decorations."""
    x, y, w, h = map(int, (x, y, w, h))
    r = min(x, v.shape[1] - x, w // 2 + 3)
    z = v[y - h // 2 : y + (h + 1) // 2, x - r : x + r].astype("f")
    c = z.mean(0)
    c -= c.mean(0)
    lum = c.mean(1)
    chrom = c - lum[:, None]
    # number of distinct colors and diversity across shelf
    m = chrom.T @ chrom / len(c)
    a, b = np.sqrt(np.maximum(0, np.linalg.eigvalsh(m)[-2:]))
    uv = np.diff(z, axis=2)
    coherence = np.linalg.norm(uv.mean(0).std(0)) / (
        np.linalg.norm(uv.std(0).mean(0)) + 3
    )
    u = abs(np.diff(lum))
    wide = (u > 12).mean()
    q = abs(np.diff(z.mean(2), axis=0)).mean()
    p = np.diff(lum)
    per = max(abs(p[j:] @ p[:-j]) for j in range(2, 8)) / (1 + p @ p)
    return [a, b, coherence, np.std(lum), wide, q, per]


def _choose(v, rgb):
    pairs = _linked(v)
    accepted = []
    for s, j, k in pairs:
        if s < 125:
            break
        args = [v[idx, 1:5] for idx in (j, k)]
        q1, q2 = np.array([_metrics(rgb, *arg) for arg in args])
        x, y, _, h = args[0]
        z, b, _, length = args[1]
        # Compare aligned strips to reject vertical fences.
        left = max(0, int((x + z) * 0.5) - 9)
        right = left + 18

        def profile(c, r, left=left, right=right):
            m = rgb[int(c) - int(r) // 2 : int(c) + (int(r) + 1) // 2, left:right].mean(
                0
            )
            return np.diff(m, axis=0).ravel()

        p1, p2 = profile(y, h), profile(b, length)
        corr = abs(p1 @ p2) / (np.linalg.norm(p1) * np.linalg.norm(p2) + 1)
        minor, major, d, lum, dens, tv, per = (q1 + q2) * 0.5
        if (
            minor > max(6, 0.24 * major)
            and d > 1.75
            and 18 < lum < 55
            and 0.4 < dens < 0.9
            and 2.7 < tv < 11
            and per < 0.44
            and corr < 0.55
        ):
            accepted.append((s, j, k))
    return accepted


def _extract(rgb, v):
    """Track a vertical band to both ends and check each flank independently."""
    _, x, y, w, h, *_ = v
    x, y, w, h = map(int, (x, y, w, h))
    ll, rr = max(0, x - int(0.7 * w)), min(rgb.shape[1], x + int(0.7 * w))
    t = max(0, y - 2 * h - 2)
    u = min(len(rgb), y + 2 * h + 3)
    c = y - t
    data = rgb[t:u, ll:rr].astype("f")
    mn = c - h // 2
    mx = mn + h
    a = np.concatenate([data * 0.4, np.diff(data, axis=2) * 0.65], 2)
    dx = np.diff(a, axis=1)
    dy = np.diff(a, axis=0)
    profile = dx[mn:mx].mean(0)
    # project each row onto its own seam profile
    mag = np.sqrt((profile**2).sum(1))
    sim = (dx * profile).sum(2) / (mag + 1)
    active = (sim[mn:mx] > 10).mean(0) > 0.55
    if active.sum() < 4:
        return []
    edge = np.abs(dy).mean((1, 2))
    corr = sim[:, active].clip(0, 48).mean(1)
    shift = np.diff(corr)
    cuts1 = edge + 0.6 * shift
    cuts2 = edge - 0.6 * shift
    roof = np.argmax(cuts1[: c - h // 3]) + 1
    bot = c + h // 3 + np.argmax(cuts2[c + h // 3 :]) + 1
    if bot - roof < 5 or bot - roof > 3.8 * h:
        return []
    strong = np.mean(sim[roof:bot] > 9, axis=0)
    mean = dx[roof:bot].mean(0)
    mags = np.linalg.norm(mean, axis=1)
    peaks = []
    for j in range(1, len(mags) - 1):
        if mags[j] < 15 or strong[j] < 0.57:
            continue
        if any(mean[j] @ mean[k] > 0 and mags[j] < mags[k] for k in [j - 1, j + 1]):
            continue
        scale = mean[j - 1 : j + 2] @ mean[j]
        left, middle, right = np.maximum(0, scale)
        peaks.append((j + 1 + (right - left) / (left + middle + right), j))
    result = []
    for (x0, j), (x1, k) in pairwise(peaks):
        w0 = x1 - x0
        height = bot - roof
        if w0 < 1.1 or not 2.2 < height / w0 < 9:
            continue
        step = np.linalg.norm(dy[:, round(x0) : round(x1)].mean(1), axis=1)
        win = max(1, round(height * 0.2))
        lo = max(0, roof - win - 1)
        hi = min(c - 1, roof + win)
        bottom_lo = max(c + 1, bot - win - 1)
        bottom_hi = min(len(step), bot + win)
        if lo >= hi or bottom_lo >= bottom_hi:
            continue
        a0 = lo + np.argmax(step[lo:hi]) + 1
        b0 = bottom_lo + np.argmax(step[bottom_lo:bottom_hi]) + 1
        sc = [mags[j], mags[k], step[a0 - 1], step[b0 - 1]]
        flank = min(strong[j], strong[k])
        ang = mean[j] @ mean[k] / (mags[j] * mags[k])
        merit = (min(sc) + 0.22 * np.mean(sc)) * (1.25 - 0.25 * ang) * flank
        if merit < 60 or b0 - a0 < 4 or not 2.2 < (b0 - a0) / w0 < 9:
            continue
        result.append((float(merit), [x0 + ll, a0 + t, x1 + ll, b0 + t], float(flank)))
    return result


def _allboxes(rgb, v):
    accepted = _choose(v, rgb)
    bands = sorted({t for _, j, k in accepted for t in (j, k)})
    boxes = []
    for t in bands:
        boxes.extend(_extract(rgb, v[t]))
    kept = []
    for q in sorted(boxes, key=lambda t: -t[0]):
        u = np.reshape(q[1], (2, 2))
        w = u[1] - u[0]
        good = True
        for old in kept:
            r = np.reshape(old[1], (2, 2))
            z = r[1] - r[0]
            if np.prod(
                np.maximum(0, np.minimum(r[1], u[1]) - np.maximum(r[0], u[0]))
            ) > 0.33 * min(np.prod(w), np.prod(z)):
                good = False
                break
        if good:
            kept.append(q)
    return kept


def detect(gray, image=None):
    """Experimental search for separately editable books using only observed seams."""
    if image is None or min(gray.shape) < 24:
        return []
    rgb = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    bands = _bands(rgb)
    if len(bands) < 2:
        return []
    measures = _feat(rgb, bands)
    if len(measures) < 2:
        return []
    found = []
    for strength, (left, top, right, bottom), reliability in _allboxes(rgb, measures):
        # Thin spines include a small share of the antialiased cover boundaries.
        margin = 0.35
        x0, x1 = left - margin, right + margin
        box = np.array([[x0, top], [x1, top], [x1, bottom], [x0, bottom]])
        outline = np.clip(box / gray.shape[::-1], 0, 1)
        found.append(
            (
                strength,
                [("book", outline)],
                RULE,
                {"flank_support": round(reliability, 4)},
            )
        )
    return found
