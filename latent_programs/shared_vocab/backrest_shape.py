"""A fitted rail above repeated vertical gaps and a separate table or seat boundary."""

import cv2 as cv
import numpy as np

from . import chair_row_shape
from .seat_shape import bar, supports


def read(g, x, y):
    """Sample normalized coordinates, retaining the input dimensions."""
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        g,
        x.reshape(len(x), -1).astype("f"),
        y.reshape(len(y), -1).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(x.shape)


def phase(z):
    """Find six alternating horizontal edge peaks at a common pitch."""
    d = cv.Sobel(z, cv.CV_32F, 1, 0, ksize=1)
    m = abs(d)
    y, x = np.where((m > 6) & (m == cv.dilate(m, np.ones((1, 3), "u1"))))
    # pair sign controls
    n = len(x) - 5
    if n <= 0:
        return np.empty((0, 5))
    s = np.sign(d[y, x])
    pitch = (x[4:-1] + x[5:] - x[:n] - x[1 : n + 1]) / 4
    ok = (y[:n] == y[5:]) & (pitch >= 3) & (pitch <= 17)
    for k in range(5):
        ok &= (s[k : k + n] != s[k + 1 : k + n + 1]) & (
            x[k + 1 : k + n + 1] - x[k : k + n] > 0.12 * pitch
        )
    for k in range(4):
        ok &= abs(x[k + 2 : k + n + 2] - x[k : k + n] - pitch) < 0.29 * pitch + 0.6
    j = np.flatnonzero(ok)
    if not len(j):
        return np.empty((0, 5))
    return np.column_stack(
        [
            x[j[:, None] + np.arange(6)].mean(1),
            y[j],
            pitch[j],
            s[j],
            m[y[j, None], x[j[:, None] + np.arange(6)]].mean(1),
        ]
    )


def seeds(g):
    return np.concatenate([phase(g), phase(cv.GaussianBlur(g, (7, 7), 1.1))])


def pick(g):
    """Estimate slat lean independently from the pitch of the edge peaks."""
    s = seeds(g)
    if not len(s):
        return
    # Reject dense, regularly repeated textures before expanding the rays.
    if len(s) > 5000:
        return
    x, y, w, pol, _f = s.T[:, :, None, None, None]
    tilt = np.array([-0.36, -0.24, -0.12, 0, 0.12, 0.24, 0.36])[None, :, None, None]
    offsets = np.linspace(-1, 1, 5)
    levels = np.linspace(-1, 1, 9)[None, None, :, None]
    yy = y + levels * w
    xx = x + (offsets + tilt * levels) * w
    a = read(g.astype("f"), xx, yy)
    d = np.diff(a, axis=-1) * pol * [-1, 1, -1, 1]
    r = 0.67 * (d > 5).mean(axis=(2, 3)) + 0.33 * np.clip(d / 24, 0, 1).mean(
        axis=(2, 3)
    )
    seen = []
    for j in np.argsort(-r.max(1)):
        k = r[j].argmax()
        m = r[j, k]
        if m <= 0.835:
            break
        u, v, p, sign, _ = s[j]
        b = tilt[0, k, 0, 0]
        if any(
            abs(v - y) < p * 1.05 and abs(x - u + (v - y) * b) < 0.69 * p
            for x, y in seen
        ):
            continue
        seen.append([u, v])
        yield m, u, v, p, b, sign


def basic(g, s):
    """Measure the consecutive interval supporting three bounded openings."""
    # hypothesis three narrow vertical openings
    a = np.array(s)
    if not len(a):
        return []
    a = a[
        (a[:, 0] > 0.835)
        & (a[:, 2] > 0.25 * a[:, 3])
        & (a[:, 2] + 0.25 * a[:, 3] < len(g))
    ]
    if not len(a):
        return []
    _m, x, y, w, t, pol = a.T[:, :, None, None]
    h = np.arange(-7, 7.01, 0.2)[None, None, :]
    z = np.arange(-4, 4.01, 0.5)[None, :, None]
    u = x + w * (z + t * h)
    v = y + w * h
    mask = (u > 0) & (u < g.shape[1]) & (v > 0) & (v < g.shape[0])
    raw = read(g.astype("f"), u, v)
    # positive gap can be either light or dark, center must be open
    d = np.diff(raw, axis=1) * np.where(z[:, :-1] % 1, 1, -1) * pol
    ok = (d > 5) & mask[:, 1:] & mask[:, :-1]
    # majority of 6 edges sustained
    cnt = ok[:, 5:11].sum(1)
    v = cnt >= 4
    v[:, 1:-1] |= v[:, :-2] & v[:, 2:]
    good = v[:, 35] & (cnt[:, 33:38].sum(1) >= 22)
    dist = np.arange(v.shape[1])
    top = np.where((dist < 35) & ~v, dist, -1).max(1) + 1
    bot = np.where((dist > 35) & ~v, dist, v.shape[1]).min(1)
    good &= (bot - top >= 9) & (bot - top <= 44) & (top > 6)
    result = []
    for j in np.flatnonzero(good):
        sl = slice(top[j], bot[j])
        norm = ok[j, :, sl].mean(1)
        if norm[5:11].mean() < 0.81 or norm[5:11].min() < 0.53:
            continue
        if (norm[:4] > 0.57).sum() + (norm[12:] > 0.57).sum() > 4:
            continue
        rr = raw[j, 5:12, sl]
        levels = rr.mean(1)
        contrast = (levels[1::2].mean() - levels[::2].mean()) * a[j, 5]
        if contrast < 9 or rr.std(1).mean() > contrast * 0.46:
            continue
        if max(levels[1::2].std(), levels[::2].std()) > contrast * 0.48:
            continue
        result.append(
            [
                *a[j],
                (top[j] - 35.5) * 0.2,
                (bot[j] - 35.5) * 0.2,
                contrast,
                norm[5:11].mean(),
                rr.std(1).mean() / contrast,
            ]
        )
    return result


def fit(g, a):
    """Compare independently sloped junctions and search for the outer rail."""
    if not len(a) or len(a) > 128:
        return []
    _m, x, y, w, t, pol, top, bot, amp, co, _noise = np.array(a).T

    # fit upper and lower termination of repeated opening
    def sample(u, v):
        return read(
            g.astype("f"),
            x[:, None, None] + w[:, None, None] * (u + t[:, None, None] * v),
            y[:, None, None] + w[:, None, None] * v,
        )

    off, tilt = np.meshgrid(np.arange(-0.8, 0.81, 0.2), np.arange(-0.45, 0.46, 0.15))
    off, tilt = off.reshape(1, -1, 1), tilt.reshape(1, -1, 1)
    cols = np.arange(-1.5, 1.51, 0.5)[None, None, :]
    values = []
    for level, d in [(top, -1), (bot, 1)]:
        edge = level[:, None, None] + off + tilt * cols
        delta = 0.23 * d
        inner = sample(cols, edge - delta)
        outer = sample(cols, edge + delta)
        base = amp[:, None]
        clean = outer.std(2) / base
        diff = (
            (inner[:, :, 1::2].mean(2) - inner[:, :, ::2].mean(2)) * pol[:, None] / base
        )
        jump = abs((outer - inner).mean(2)) / base
        strength = (
            diff.clip(0, 1) * 0.60
            - 0.86 * clean.clip(0, 1.5)
            + 0.24 * jump.clip(0, 1.5)
            - 0.12 * abs(off[0, :, 0])
        )
        i = strength.argmax(1)
        u = np.arange(len(a))
        values.append(
            [
                level + off[0, i, 0],
                tilt[0, i, 0],
                strength[u, i],
                clean[u, i],
                diff[u, i],
                jump[u, i],
            ]
        )
    up, ang, su, cu, _du, _ju = values[0]
    low, ba, sl, cl, _dl, _jl = values[1]
    # score crest lying above opening; over full width plus extra endpoints, consistency
    off, tilt, curve = np.meshgrid(
        np.arange(0.35, 2.26, 0.2), np.arange(-0.24, 0.25, 0.12), [0, 0.12]
    )
    off, tilt, curve = (
        off.reshape(1, -1, 1),
        tilt.reshape(1, -1, 1),
        curve.reshape(1, -1, 1),
    )
    u = np.linspace(-1.85, 1.85, 14)[None, None, :]
    v = up[:, None, None] + (ang[:, None, None] + tilt) * u - off + curve * u * u
    upper = sample(u, v - 0.24)
    lower = sample(u, v + 0.24)
    jump = upper - lower
    dir = np.sign(jump.mean(2))
    aligned = (jump * dir[:, :, None] > np.maximum(5, amp[:, None, None] * 0.19)).mean(
        2
    )
    top_power = abs(jump.mean(2)) / amp[:, None]
    base_noise = lower.std(2) / amp[:, None]
    crest = (
        aligned
        + 0.16 * top_power.clip(0, 1.5)
        - 0.40 * base_noise.clip(0, 1)
        - 0.21 * abs(tilt[0, :, 0])
        - 0.05 * off[0, :, 0]
    )
    j = crest.argmax(1)
    r = np.arange(len(a))
    h = off[0, j, 0]
    s = ang + tilt[0, j, 0]
    c = curve[0, j, 0]
    # ridge reaches edges but cannot repeat indefinitely
    far = np.r_[np.linspace(-4.4, -3.2, 5), np.linspace(3.2, 4.4, 5)][None, None, :]
    vf = (
        up[:, None, None]
        + s[:, None, None] * far
        - h[:, None, None]
        + c[:, None, None] * far * far
    )
    beyond = sample(far, vf - 0.24) - sample(far, vf + 0.24)
    b = (beyond[:, 0, :] * dir[r, j, None] > np.maximum(5, amp[:, None] * 0.23)).mean(1)
    post = np.arange(-2.5, 2.51, 0.5)[None, None, :]
    lowerrail = low[:, None, None] + ba[:, None, None] * post
    cut = (sample(post, lowerrail + 0.62).std(2) / amp[:, None])[:, 0]
    height = low - up
    return np.column_stack(
        [
            x,
            y,
            w,
            t,
            pol,
            amp,
            co,
            up,
            ang,
            su,
            cu,
            low,
            ba,
            sl,
            cl,
            h,
            s,
            c,
            crest[r, j],
            top_power[r, j],
            b,
            cut,
            height,
        ]
    )


def local(g, q):
    """Trace individual slats and optionally a seat with measured legs."""
    (
        x,
        y,
        w,
        t,
        pol,
        amp,
        co,
        up,
        ang,
        su,
        cu,
        low,
        ba,
        sl,
        cl,
        h,
        s,
        c,
        crest,
        power,
        b,
        cut,
        height,
    ) = q

    def path(u, v):
        return [x + w * (u + t * v) + 0.5, y + w * v + 0.5]

    def sample(u, v):
        return read(g.astype("f"), x + w * (u + t * v), y + w * v)

    u = np.arange(-5, 5.01, 0.5)[None, :]
    mid = sample(u, (up + low) * 0.5 + (ang + ba) * u * 0.5)[0]
    rail = sample(
        np.arange(-1.5, 1.51, 0.5)[None, :],
        up + ang * np.arange(-1.5, 1.51, 0.5)[None, :] - h * 0.43,
    )[0]
    # determine which edge phase belongs to the cap
    center = (mid[8:13:2].mean() + mid[7:14:2].mean()) * 0.5
    phase = 0.5 if (center - rail.mean()) * pol > 0 else 0
    sign = pol if phase == 0 else -pol
    # A continued band of apertures would require an indefinite rail
    line = abs(np.diff(mid))
    again = line > amp * 0.5
    span = max(again[:6].sum(), again[-6:].sum())
    if span >= 5:
        return
    legs = (
        su > 0.30
        and sl > 0.30
        and crest > 0.9
        and co > 0.93
        and power > 0.75
        and b < 0.29
        and height > 3
        and h > 1.1
        and cut > 0.45
    )
    covered = (
        crest > 0.9
        and su > 0.5
        and sl > 0.46
        and abs(ang - ba) > 0.2
        and power > 1.2
        and abs(t) > 0.05
        and cut < 0.48
        and co > 0.91
        and abs(ang) < 0.36
        and abs(ba) < 0.36
        and cu < 0.22
        and cl < 0.29
    )
    if not (legs or covered):
        return
    base = x + w * t * low
    bars = []
    if legs:
        bars = supports(g.astype("f"), base, y + w * (low + 0.43), w, 0, sign)
        if len(bars) < 3 or np.ptp([r[0] for r in bars]) < 3.2:
            return
    # Include slats while separated from their neighbours
    ribs = list(np.arange(-1.5, 1.51, 1) if phase else np.arange(-1, 1.01, 1))
    for d in [-1, 1]:
        edge = max(ribs) if d > 0 else min(ribs)
        for k in [1, 2]:
            off = edge + d * k
            j = round(off * 2 + 10)
            if sign * (mid[j] - mid[j - d]) < amp * 0.33:
                break
            ribs.append(off)
    left, right = min(ribs) - 0.36, max(ribs) + 0.36
    # End the top rail where its material changes
    for d in [-1, 1]:
        edge = left if d < 0 else right
        trial = edge + d * np.arange(0.1, 2.01, 0.1)[None, :]
        val = sample(trial, up + ang * trial - h * 0.45)
        keep = np.flatnonzero(abs(val[0] - rail.mean()) > max(12, amp * 0.48))
        length = min(1.5, keep[0] * 0.10 if len(keep) else 1.5)
        if d < 0:
            left -= length
        else:
            right += length
    if covered:
        # A rail ending past the last rib can carry another post. Require a
        # corresponding edge relative to material on one side of its length.
        for side, edge in [(-1, left), (1, right)]:
            u = edge - 0.30 * side
            if min(abs(u - k) for k in ribs) < 0.72:
                continue
            v = np.linspace(up + ang * u + 0.12, low + ba * u - 0.12, 9)[None, :]
            rod = sample(u, v)
            a = sample(u - 0.48, v)
            b = sample(u + 0.48, v)
            if (
                np.maximum(abs((rod - a).mean()), abs((rod - b).mean())) > 0.23 * amp
                and rod.std() < amp * 0.6
            ):
                ribs.append(u)
    cap = [
        path(u, min(up + ang * u - 0.19, up + s * u - h + c * u * u))
        for u in np.linspace(left, right, 6)
    ]
    cap += [path(u, up + ang * u) for u in [right, left]]
    parts = [("chair", np.array(cap))]
    for u in ribs:
        a = path(u, up + ang * u - 0.03)
        end = path(u, low + ba * u)
        parts.append(("chair_slat", bar(a, end, w * (0.255 if covered else 0.23))))
    if legs:
        a = y + w * (low + 0.44)
        xs = [base + w * offset for offset, _, _ in bars]
        parts.append(
            (
                "seat",
                np.array(
                    [
                        [q, a + k * w]
                        for q, k in [
                            (min(xs) - w, -0.41),
                            (max(xs) + w, -0.41),
                            (max(xs) + w, 0.41),
                            (min(xs) - w, 0.41),
                        ]
                    ]
                ),
            )
        )
        for (offset, slope, length), foot in zip(bars, xs):
            parts.append(
                (
                    "chair_leg",
                    bar(
                        [foot, a], [foot + slope * length * w, a + length * w], w * 0.32
                    ),
                )
            )
    polys = [(role, np.clip(poly, [0, 0], g.shape[::-1])) for role, poly in parts]
    return float(su + sl + crest), polys


def decode(g, features):
    """Prefer the strongest sum of top, bottom and crest support."""
    seen = []
    for q in sorted(features, key=lambda a: -a[9] - a[13] - a[18]):
        x, y, w = q[:3]
        if any(np.hypot(x - a, y - b) < 3.0 * w for a, b in seen):
            continue
        p = local(g, q)
        if p:
            yield p
            seen.append((x, y))


def propose(g):
    """Return whole chair families in coordinates of the unpadded frame."""
    yield from decode(g, fit(g, basic(g, list(pick(g)))))


def combined(gray):
    """Keep earlier row detections ahead of the independent backrest test."""
    yield from chair_row_shape.propose(gray)
    yield from propose(gray)
