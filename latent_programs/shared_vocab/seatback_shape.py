"""Locate distinct backrests through interruption of the uprights or shared support.

Use luminance geometry at 160 pixels. The observed tabletop can hide the
legs. One independently movable chair owns only its visible parts.
"""

import cv2 as cv
import numpy as np

from . import banquet_shape as banquet


def peaks(g):
    """Find parallel ridges with a common repeat distance and polarity."""
    f = g.astype("f")
    result = []
    for w in [3, 4, 5, 6, 7, 8, 9, 10, 12]:
        if g.shape[1] <= 3 * w + 2 * (w // 2):
            break
        z = cv.blur(f, (max(1, w // 5), w))
        k = w // 2
        amplitude = z[:, k:-k] - 0.5 * (z[:, : -2 * k] + z[:, 2 * k :])
        stack = np.stack(
            [amplitude[:, d * w : d * w + amplitude.shape[1] - 3 * w] for d in range(4)]
        )
        a = stack.mean(0)
        b = np.minimum(abs(a), np.min(stack * np.sign(a), axis=0))
        good = b + 0.25 * abs(a)
        y, x = np.where(
            (good == cv.dilate(good, np.ones((w + 1, w + 1), "u1")))
            & (b > 7)
            & (abs(a) > 15)
        )
        if len(y):
            result.append(
                np.column_stack(
                    [
                        x + k + 1.5 * w,
                        y,
                        np.full(len(x), w),
                        np.sign(a[y, x]),
                        good[y, x],
                    ]
                )
            )
    return np.vstack(result) if result else np.empty((0, 5))


def details(g, m):
    """Sample in quarter-pitch increments. Measure the end of every opening."""
    x, y, w, s, peak = m.T
    xx = np.arange(-3.5, 3.6, 0.25)
    yy = np.arange(-5, 5.1, 0.25)
    rx = x[:, None, None] + xx * w[:, None, None]
    ry = y[:, None, None] + yy[None, :, None] * w[:, None, None]
    rx, ry = np.broadcast_arrays(rx, ry)
    arr = cv.remap(
        g,
        rx.reshape(-1, len(xx)).astype("f"),
        ry.reshape(-1, len(xx)).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(rx.shape)
    z = arr.astype("f") * s[:, None, None]
    bars = z[:, :, 8:21:4]
    gaps = z[:, :, 10:20:4]
    d = np.minimum(bars[:, :, 1:], bars[:, :, :3]) - gaps
    ref = np.maximum(5, peak * 0.26)
    strength = (d > ref[:, None, None]).sum(2) + (d > 0).sum(2)
    selected = strength >= 5
    a = np.argmax(~selected[:, 20::-1], axis=1)
    b = np.argmax(~selected[:, 20:], axis=1)
    keep = (a >= 2) & (b >= 2) & (a + b > 7) & (a + b <= 25)
    m = m[keep]
    a = a[keep]
    b = b[keep]
    z = z[keep]
    d = d[keep]
    if not len(m):
        return np.empty((0, 15))
    k = np.arange(len(m))
    top = 20 - a
    bottom = 20 + b

    def at(row, from_x, to_x):
        return z[k[:, None], row, from_x:to_x]

    # inspect material consistency in posts and gaps
    topcap = at((top[:, None] - np.arange(0, 5)).clip(0, 40), 8, 21)
    bottomsurface = at((bottom[:, None] + np.arange(1, 7)).clip(0, 40), 8, 21)
    visible = np.linspace(top + 1, bottom - 1, 7).round().astype(int).T
    slope = np.mean(d[k[:, None], visible], axis=(1, 2))
    post = z[k[:, None], visible, 8:21:4]
    hole = z[k[:, None], visible, 10:20:4]

    def flat(z):
        return z.std(1).mean(1)

    spread = flat(post) + flat(hole)
    center = np.mean(post, axis=(1, 2))
    back = np.mean(hole, axis=(1, 2))
    cs = topcap[:, 1:3, :].mean(1)
    closure = cs[:, 2:11:4].mean(1) - back
    rail = abs(cs.mean(1) - center)
    surface = bottomsurface.std((1, 2))
    upper = topcap[:, 1:4, :].std((1, 2))
    wing = (
        z[k[:, None], visible][:, :, [0, 4, 24, 28]]
        - z[k[:, None], visible][:, :, [2, 6, 22, 26]]
    )
    fan = (wing.mean(1) > slope[:, None] * 0.5).sum(1)
    return np.column_stack(
        [m, top, bottom, slope, spread, closure, rail, surface, upper, fan, center]
    )


def scan(g):
    m = peaks(g)
    if len(m):
        return details(g, m[np.argsort(-m[:, 4])[:100]])
    return np.empty((0, 15))


def slats(g, m):
    """Only admit posts under a transverse rail ending at a smooth plane."""
    _, y, w, _, _, a, b, val, noise, closure, rail, surface, cap, steps, _ = m.T
    ok = (
        (val > 12)
        & (noise < 0.75 * val)
        & (closure > 0.6 * val)
        & (rail < 0.5 * val)
        & (surface < 0.48 * val)
        & (cap < 0.5 * val)
        & (steps < 3)
        & (y > 5 * w)
        & (y + (b - 20) / 4 * w + 1.4 * w < len(g))
        & (b - a > 8)
    )
    z = m[ok]
    if not len(z):
        return
    for r in z:
        x, y, w, s, _, a, b, val, *_ = r
        t = y + (a - 20) / 4 * w
        low = y + (b - 20) / 4 * w
        if t < 2 * w:
            continue
        # A bench or railing carries on beyond a single chair.
        nearby = m[(abs(m[:, 1] - y) < 3 * w) & (abs(m[:, 2] - w) < 0.3 * w)]
        if np.any((abs(nearby[:, 0] - x) > 3 * w) & (abs(nearby[:, 0] - x) < 6 * w)):
            continue
        u, v = np.meshgrid(np.arange(-3.5, 3.6, 0.125), np.arange(-2.5, 0, 0.125))
        h = s * cv.remap(
            g,
            (x + u * w).astype("f"),
            (t + v * w).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        c = h[:, 16:41]
        delta = c[6:] - c[:-6]
        strength = np.mean(np.clip(delta, -100, 100), axis=1)
        j = strength.argmax()
        if strength[j] < max(15, 0.58 * val) or np.mean(delta[j] > 0.35 * val) < 0.76:
            continue
        top = t + (v[j, 0] + 0.375) * w
        if top + 0.58 * w > t:
            continue
        # align the newly found rail to both ends
        vs = np.mean(h[j + 5 : j + 8], axis=0) - np.mean(h[j : j + 3], axis=0)
        active = vs > val * 0.25
        lt = 28 - int(np.argmax(~active[28::-1]))
        rt = 28 + int(np.argmax(~active[28:]))
        width = (rt - lt) / 8
        if width < 3.5 or width > 6.8:
            continue
        center = x + (lt + rt - 56) * w / 16
        # tabletop should extend in depth under the upright posts
        u, v = np.meshgrid(np.arange(-1.4, 1.5, 0.1), np.arange(0.4, 2.4, 0.1))
        plane = s * cv.remap(
            g,
            (x + u * w).astype("f"),
            (low + v * w).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        if plane.std() > 0.4 * val or abs(np.diff(plane, axis=0)).mean() > 0.045 * val:
            continue
        # A one-pixel stripe can disappear exactly between two sample lines.
        # Check the native texture too, before accepting an occluding surface.
        patch = g[
            round(low + 0.5 * w) : round(low + 2 * w),
            max(0, round(x - w)) : round(x + w),
        ].astype("f")
        if min(patch.shape) < 2 or abs(np.diff(patch, axis=0)).mean() > 0.15 * val:
            continue
        if abs(center - x) > w or top < 0:
            continue
        yield center, top, w, t, low, width, val, strength[j], x


RULE = "interrupted slats under a finite rail"
PAIRED = "independent backrests on a common support"


def block(left, top, right, bottom, size):
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    return np.clip((corners + 0.5) / size, 0, 1)


def spindle_parts(row, size):
    x, top, w, t, low, width, _, _, axis = row
    left = x - 0.5 * w * width
    right = x + 0.5 * w * width
    yield "chair", block(left, top, right, t, size)
    # Retain open air between uprights instead of filling the whole back.
    for i in np.arange(-2.5, 3):
        post = axis + i * w
        if left < post < right:
            yield (
                "chair_slat",
                block(post - 0.24 * w, t - 0.1 * w, post + 0.24 * w, low, size),
            )


def paired(g):
    """Check that no continuous edge joins the tops of adjacent backs."""
    proposals = list(banquet.propose(g))
    size = np.array(g.shape[::-1])
    for i, (score, parts) in enumerate(proposals):
        q = parts[0][1] * size
        if len(parts) > 1:
            near = []
            for j, (_, items) in enumerate(proposals):
                if i == j or len(items) == 1:
                    continue
                a = items[0][1] * size
                if abs(q[0, 1] - a[0, 1]) > 0.4 * np.ptp(q[:, 0]):
                    continue
                left, right = sorted([q, a], key=lambda r: r[0, 0])
                width = np.mean([np.ptp(left[:, 0]), np.ptp(right[:, 0])])
                gap = right[0, 0] - left[1, 0]
                if not 0.22 * width < gap < 1.48 * width:
                    continue
                u, v = np.meshgrid(
                    np.linspace(0.25, 0.75, 6), np.linspace(0.09, 0.22, 4)
                )
                x = left[1, 0] + u * gap
                y = left[1, 1] + u * (right[0, 1] - left[1, 1]) + v * width
                ref = cv.remap(g, x.astype("f"), y.astype("f"), cv.INTER_LINEAR)
                flank = []
                for rail in (left, right):
                    xx = rail[0, 0] + u * (rail[1, 0] - rail[0, 0])
                    yy = rail[0, 1] + v * width
                    flank.append(
                        cv.remap(
                            g, xx.astype("f"), yy.astype("f"), cv.INTER_LINEAR
                        ).mean()
                    )
                near.append(ref.mean() - max(flank))
            if not near or min(near) < 20:
                continue
            detail = {"gap_contrast": round(float(min(near)), 4)}
        else:
            # A rolled highlight must fade into a recess and sit above a
            # lower plane darker than its crest. Reject bright flat ledges.
            u, v = np.meshgrid(
                np.linspace(0.16, 0.84, 10),
                np.array([0.09, 0.16, 0.23, 1.25, 1.38, 1.51]),
            )
            points = (
                q[0] + u[:, :, None] * (q[1] - q[0]) + v[:, :, None] * (q[3] - q[0])
            )
            z = cv.remap(
                g,
                points.astype("f"),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            contrast = z[:3].mean() - z[3:].mean()
            if contrast < 30:
                continue
            detail = {"highlight_contrast": round(float(contrast), 4)}
        yield score, parts, PAIRED, detail


def detect(gray, image=None):
    """Return normalized visible parts with no need to detect an occupant."""
    if min(gray.shape) < 24:
        return []
    size = np.array(gray.shape[::-1])
    result = list(paired(gray))
    accepted = []
    for row in sorted(slats(gray, scan(gray)), key=lambda r: -r[6] - r[7]):
        if any(
            np.hypot(row[0] - cx, row[1] - cy) < 2.5 * max(row[2], w)
            for cx, cy, w in accepted
        ):
            continue
        parts = list(spindle_parts(row, size))
        if len(parts) < 5:
            continue
        accepted.append(row[:3])
        result.append(
            (
                float(row[6] + row[7]),
                parts,
                RULE,
                {"pitch": float(row[2]), "rail_contrast": round(float(row[7]), 4)},
            )
        )
    return result
