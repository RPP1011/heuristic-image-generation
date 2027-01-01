"""Find four-tine forks, including heads cut off at the frame boundary.

Search both axes of an unpadded 160-long-side grayscale camera image. Distances
after rectification are in tine pitches. All exported coordinates are pixels.
The only appearance inputs are relative intensities in the same photograph.
"""

import cv2 as cv
import numpy as np


def repeated(g):
    """Four regular maxima alternating with three minima or the reverse."""
    a = g.astype("f")
    dif = np.diff(a, axis=1)
    first = dif[:, :-1]
    second = dif[:, 1:]
    y, x = np.nonzero(((first > 1) & (second <= 0)) | ((first < -1) & (second >= 0)))
    x = x + 1
    if len(x) < 7:
        return np.empty((0, 4))
    xx = np.lib.stride_tricks.sliding_window_view(x, 7)
    span = x[6:] - x[:-6]
    good = (y[6:] == y[:-6]) & (span >= 7) & (span <= 22)
    xx = xx[good]
    yy = y[:-6][good]
    if not len(yy):
        return np.empty((0, 4))
    d = span[good] / 3
    # allow small nonlinearities
    ok = (
        np.max(abs(xx[:, [2, 4]] - xx[:, 0:1] - [1, 2] * d[:, None]), 1)
        < 0.29 * d + 0.4
    ) & (
        np.max(abs(xx[:, [1, 3, 5]] - xx[:, 0:1] - [0.5, 1.5, 2.5] * d[:, None]), 1)
        < 0.25 * d + 0.5
    )
    xx = xx[ok]
    yy = yy[ok]
    d = d[ok]
    change = np.diff(a[yy[:, None], xx], axis=1)
    polarity = np.sign(-change[:, 0])
    contrast = change * polarity[:, None] * np.array([-1, 1] * 3)
    ok = (contrast.min(1) > 4) & (contrast.mean(1) > 12)
    return np.column_stack([xx[ok].mean(1), yy[ok], d[ok], polarity[ok]])


def read(g, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        g,
        x.reshape(len(x), -1).astype("f"),
        y.reshape(len(x), -1).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(x.shape)


def persistence(g, c):
    x, y, w, sign = c.T[:, :, None, None, None]
    slopes = np.linspace(-1, 1, 13)[None, :, None, None]
    t = np.linspace(-1.35, 1.35, 9)[None, None, :, None]
    v = np.arange(-1.5, 1.6, 0.5)[None, None, None, :]
    # sample along prong direction, check each repeated line
    yoff = t * w / (1 + slopes**2)
    xx = x + w * v + yoff * slopes
    yy = y + yoff
    vals = read(g.astype("f"), xx, yy)
    diff = np.diff(vals, axis=3) * sign * np.array([-1, 1] * 3)
    score = (diff > 4).mean((2, 3))
    return np.column_stack([score.max(1), slopes.ravel()[score.argmax(1)]])


def nearby(g, c):
    # identify same patterns on neighboring rows via centered extrema
    x, y, w, s = c.T
    keep = (y >= 2) & (y < len(g) - 2)
    c = c[keep]
    if not len(c):
        return c
    x, y, w, s = c.T
    sh = np.array([-1, 0, 1])[None, :, None]
    xx = x[:, None, None] + w[:, None, None] * np.arange(-1.5, 1.51, 0.5)
    a = g.astype("f")
    val = read(a, xx + sh, y[:, None, None] + 1)
    val2 = read(a, xx - sh, y[:, None, None] - 1)
    d1 = np.diff(val, axis=2) * s[:, None, None] * np.array([-1, 1] * 3)
    d2 = np.diff(val2, axis=2) * s[:, None, None] * np.array([-1, 1] * 3)
    agree = np.maximum(0, np.minimum(d1, d2))
    count = (agree > 3).sum(2)
    ok = (count.max(1) >= 5) & (agree.mean(2).max(1) > 8)
    return c[ok]


def scan(g):
    c = repeated(g)
    if not len(c):
        return
    a = nearby(g, c)
    if not len(a):
        return
    p = persistence(g, a)
    res = np.column_stack([a, p])
    return res[res[:, 4] >= 0.9]


def extract(g):
    """Return center x and y, pitch, angle, polarity and alignment score."""
    vals = []
    for k, img in enumerate((g, g.T)):
        pp = scan(img)
        if pp is None or not len(pp):
            continue
        a, b, w, s, score, slope = pp.T
        angle = np.arctan2(np.ones(len(slope)), slope)
        if k == 1:
            a, b = b, a
            angle = np.pi / 2 - angle
        vals.extend(
            np.column_stack([a, b, w / np.sqrt(1 + slope * slope), angle, s, score])
        )
    return np.array(vals)


def vec(g, c, t, v):
    a, b, w, r = c[:, :4].T[:, :, None, None]
    ux = np.cos(r) * w
    uy = np.sin(r) * w
    xx = a + t * ux - v * uy
    yy = b + t * uy + v * ux
    return read(g.astype("f"), xx, yy)


def rect(g, c):
    """Find the uninterrupted longitudinal run of alternating edges."""
    t = np.arange(-7, 7.01, 0.25)[:, None]
    v = np.arange(-3, 3.1, 0.5)
    q = vec(g, c, t, v)
    amp = np.diff(q, axis=2) * c[:, 4, None, None] * np.array([1, -1] * 6)
    stable = (amp[:, :, 3:9] > 4).sum(2) >= 5
    cols = np.arange(len(t))
    j = cols[len(t) // 2]
    a = np.max(np.where(~stable[:, :j], cols[:j] + 1, 0), axis=1)
    b = np.min(np.where(~stable[:, j + 1 :], cols[j + 1 :] - 1, len(t) - 1), axis=1)
    support = (cols >= a[:, None]) & (cols <= b[:, None])
    A = support.sum(1)
    inner = np.einsum("ij,ijk->ik", support.astype("f"), amp) / A[:, None]
    contrast = np.maximum(1.0, inner[:, 3:9].mean(1))
    outside = np.maximum(0, inner[:, [0, 1, 10, 11]]).mean(1) / contrast
    consistency = inner[:, 3:9].min(1) / contrast
    beyond = (stable & ~support).sum(1)
    return np.column_stack([t[a, 0], t[b, 0], contrast, outside, consistency, beyond])


def bounded_runs(g, c):
    m = rect(g, c)
    a, b, mn, o, k, e = m.T
    keep = (
        (b - a >= 3.5)
        & (b - a <= 9)
        & (mn > 12)
        & (o < 0.14)
        & (k > 0.5)
        & (e <= 2)
        & (a < -0.2)
        & (b > 0.2)
    )
    return np.column_stack([c[keep], m[keep]])


def points(c, t, v):
    a, b, w, r = c[:4]
    return np.stack(
        [
            a + w * (t * np.cos(r) - v * np.sin(r)),
            b + w * (t * np.sin(r) + v * np.cos(r)),
        ],
        -1,
    )


def features(g, c):
    a, b, amp = c[:, 6:9].T
    t = (
        a[:, None, None]
        + (b - a)[:, None, None] * np.linspace(0.1, 0.9, 18)[None, :, None]
    )
    v = np.arange(-3, 3.01, 0.25)
    q = vec(g, c, t, v)
    # average transverse, average along prong, symmetry
    averages = q.mean(1)
    centered = q - q.mean(2, keepdims=True)
    lateral = np.abs(np.diff(averages, axis=1))[:, [0, 1, 2, 21, 22, 23]].mean(1) / amp
    stability = np.mean(np.std(centered[:, :, 6:19:2], axis=1), axis=1) / amp
    return (lateral < 0.21) & (stability < 0.34)


def tines(g, c):
    # Line response at outer margins and across section before/after ends
    a, b = c[:, 6:8].T
    t = (
        a[:, None, None]
        + (b - a)[:, None, None] * np.linspace(0.08, 0.92, 19)[None, :, None]
    )
    v = np.arange(-3, 3.001, 0.5)
    q = vec(g, c, t, v)

    stripe = (q[:, :, 3:10:2] - 0.5 * (q[:, :, 2:9:2] + q[:, :, 4:11:2])) * c[
        :, 4, None, None
    ]
    surround = (q[:, :, [1, 11]] - 0.5 * (q[:, :, [0, 10]] + q[:, :, [2, 12]])) * c[
        :, 4, None, None
    ]
    normalized = stripe / c[:, 8, None, None]
    neigh = surround / c[:, 8, None, None]
    # A comb pattern must terminate on both ends of the measured run.
    results = []
    for end, d in [(a, -1), (b, 1)]:
        z = vec(
            g, c, end[:, None, None] + d * np.linspace(0.5, 3.5, 10)[None, :, None], v
        )
        ext = z[:, :, 3:10:2] - 0.5 * (z[:, :, 2:9:2] + z[:, :, 4:11:2])
        ext = ext * c[:, 4, None, None] / c[:, 8, None, None]
        results.append((ext > 0.3).mean((1, 2)))
    return np.column_stack(
        [
            normalized.mean(1).min(1),
            np.maximum(neigh, 0).mean((1, 2)),
            (normalized > 0.24).mean((1, 2)),
            *results,
        ]
    )


def shaft(g, c):
    """Fit a narrow handle in either direction with allowance for a bend."""
    r, angle = c[2:4]
    A, B = c[6:8]
    allbest = []
    for start, d in ((A, -1), (B, 1)):
        slip, rot = np.array(
            np.meshgrid(np.linspace(-1.25, 1.25, 9), np.linspace(-0.43, 0.43, 29))
        ).reshape(2, -1, 1)
        t = np.linspace(2.8, 23, 36)
        v = slip + rot * t
        x, y = points(c, start + d * t, v).transpose(2, 0, 1)
        valid = (x > 1) & (x < g.shape[1] - 2) & (y > 1) & (y < len(g) - 2)
        g = g.astype("f")
        P = read(
            g,
            x[:, :, None] - r * np.sin(angle) * np.linspace(-1.4, 1.4, 11),
            y[:, :, None] + r * np.cos(angle) * np.linspace(-1.4, 1.4, 11),
        )
        center = P[:, :, 5]
        left = P[:, :, 1:3].mean(2)
        right = P[:, :, 8:10].mean(2)
        single = np.minimum(center - left, center - right)
        dual = np.minimum(left - center, right - center)
        # contrast and central specularity on metal
        edge = np.diff(P, axis=2)
        strength = lambda x: np.clip((x - 4) / 18, 0, 1)
        paired = np.maximum(strength(single), strength(dual))
        opposite = np.maximum(
            np.minimum(edge[:, :, :5].max(2), -edge[:, :, 5:].min(2)),
            np.minimum(-edge[:, :, :5].min(2), edge[:, :, 5:].max(2)),
        )
        evidence = 0.6 * paired + 0.4 * strength(opposite)
        # continuity of lateral profile
        accum = np.cumsum(evidence * valid - 0.43, axis=1)
        accum[:, 0:6] = 0
        j, k = np.unravel_index(accum.argmax(), accum.shape)
        allbest.append([accum[j, k], start, d, t[k], slip[j, 0], rot[j, 0]])
    return max(allbest)


def inspect(g, c):
    strength = tines(g, c)
    out = []
    for j, row in enumerate(c):
        a, b = row[6:8]
        solid, neighbor, side, pre, post = strength[j]
        if solid <= 0.70 or neighbor > 0.115 or side < 0.9 or max(pre, post) > 0.32:
            continue
        x, y = points(row, np.array([a, b]), 0).T
        ux, uy = np.cos(row[3]) * row[2], np.sin(row[3]) * row[2]
        lengths = []
        for ex, ey, d in ((x[0], y[0], -1), (x[1], y[1], 1)):
            reach = min(
                (g.shape[1] - 1 - ex if d * ux > 0 else ex) / max(0.001, abs(ux)),
                (len(g) - 1 - ey if d * uy > 0 else ey) / max(0.001, abs(uy)),
            )
            lengths.append(reach)
        sh = shaft(g, row)
        out.append(np.r_[row, strength[j], lengths, sh])
    return np.array(out)


def extension(g, c, start, d, t, slip, rot):
    """Follow faint same-polarity support beyond the high-contrast handle."""
    ts = np.arange(2.5, 32, 0.25)
    v = np.arange(-1.8, 1.81, 0.15)
    pts = points(c, start + d * ts[:, None], slip + rot * ts[:, None] + v)
    vals = read(g.astype("f"), *pts.transpose(2, 0, 1))
    n = vals.shape[1] // 2
    center = vals[:, n - 3 : n + 4].mean(1)
    left = vals[:, :5].mean(1)
    right = vals[:, -5:].mean(1)

    avg = 0.5 * (left + right) - center
    pol = np.sign(np.median(avg[ts < t]))
    evidence = pol * avg > 5
    ok = (
        (pts[:, n, 0] >= 0)
        & (pts[:, n, 0] < g.shape[1])
        & (pts[:, n, 1] >= 0)
        & (pts[:, n, 1] < len(g))
    )
    cut = np.where(ts >= t)[0][0]
    for j in range(cut, len(ts)):
        if not ok[j] or evidence[j - 7 : j + 1].sum() < 2:
            break

    return ts[j]


def outline(g, row):
    a, b = row[6:8]
    e1, e2, shscore, start, d, t, slip, rot = row[-8:]
    c = row
    if shscore < 7:
        start, d, t, slip, rot = (a, -1, e1, 0, 0) if e1 < e2 else (b, 1, e2, 0, 0)
    else:
        t = extension(g, c, start, d, t, slip, rot)
    tip = b if d < 0 else a
    tip -= d * 0.97
    # The root is the short bridge joining the four tapered tines.
    base = points(
        c,
        start + d * np.array([0, 0, 1.2, 2.65, 2.65, 1.2]),
        np.array([-1.95, 1.95, 1.78, 0.75, -0.75, -1.78]),
    )
    fam = [("fork", base)]
    for off in (-1.5, -0.5, 0.5, 1.5):
        q = points(
            c,
            np.array([tip, tip, start, start]),
            off + np.array([-0.21, 0.21, 0.34, -0.34]),
        )
        fam.append(("fork_tine", q))
    if t > 2.65:
        ts = np.array([2.45, t, t, 2.45])
        v = slip + rot * ts + np.array([-0.78, -1.12, 1.12, 0.78])
        q = points(c, start + d * ts, v)
        fam.append(("utensil_handle", q))
    out = []
    for role, poly in fam:
        q = np.clip(poly + 0.5, 0, g.shape[1::-1])
        if abs(cv.contourArea(q.astype("f"))) > 0.5:
            out.append((role, q))
    return out


def _neck(g, row, e1, e2):
    """At the image edge require a visible bridge between the prongs.

    Four separate lines inside a blank margin otherwise count as a fork.
    """
    start, distance = (row[6], -e1) if e1 < e2 else (row[7], e2)
    t = start + distance * np.linspace(0.55, 0.9, 5)[:, None]
    q = vec(g, row[None], t, np.linspace(-2.5, 2.5, 13))[0]
    center = q[:, 3:10].mean(1)
    sides = 0.5 * (q[:, :3].mean(1) + q[:, 10:].mean(1))
    return abs(np.median(center - sides)) > 0.10 * row[8]


def candidates(g, c):
    if not len(c):
        return
    x, y, w, r, _, q, a, b, amp, out, ratio, _ = c.T
    X = x[:, None] + w[:, None] * np.column_stack([a, b]) * np.cos(r)[:, None]
    Y = y[:, None] + w[:, None] * np.column_stack([a, b]) * np.sin(r)[:, None]
    dist = np.stack([X, Y, len(g) - Y, g.shape[1] - X]).min((0, 2))
    ok = (
        (dist > 0)
        & (b - a > 4.5)
        & (b - a < 8.1)
        & (a > -7)
        & (b < 7)
        & (q >= 0.92)
        & (out < 0.035)
        & (ratio > 0.66)
        & (amp > 28)
    )
    c = c[ok]
    if not len(c):
        return
    c = c[features(g, c)]
    if not len(c):
        return
    for row in inspect(g, c):
        solid = row[12]
        e1, e2, ss, _, _, _, slip, rot = row[-8:]
        clipped = min(e1, e2) < 3.8 and max(e1, e2) > 6 and solid > 0.78
        supported = ss > 7 and abs(slip) < 1 and abs(rot) < 0.32
        if not supported and not (clipped and _neck(g, row, e1, e2)):
            continue
        score = row[5] + row[10] + solid + ss * 0.02
        yield float(score), row


def propose(gray):
    """Yield (score, [(role, polygon), ...]) with the fork neck as root."""
    if min(gray.shape) < 13:
        return
    hypotheses = extract(gray)
    kept = []
    for j in range(0, len(hypotheses), 300):
        sample = bounded_runs(gray, hypotheses[j : j + 300])
        kept.extend(candidates(gray, sample))
    yield from _families(gray, kept)


def _families(gray, kept):
    """Merge nearby votes from the same four tines, leaving other forks free."""
    seen = []
    for score, row in sorted(kept, key=lambda s: -s[0]):
        x, y, w = row[:3]
        if any(np.hypot(x - u, y - v) < 6 * max(w, pitch) for u, v, pitch in seen):
            continue
        parts = outline(gray, row)
        if parts and parts[0][0] == "fork":
            seen.append((x, y, w))
            yield score, parts
