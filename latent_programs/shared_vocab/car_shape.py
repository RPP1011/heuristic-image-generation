"""Search for a front or rear car body above an extended road contact.

At this scale a single horizontal band also occurs under signs, ovens and
other vehicles. Require simultaneous evidence from different parts of the
structure. The only input is the unpadded luminance frame.
"""

import cv2 as cv
import numpy as np


def _runs(g):
    """Lower edges wider than a wheel, with unobstructed space beneath."""
    h, w = g.shape
    f = cv.GaussianBlur(g.astype("f"), (3, 3), 0.7)
    v = f[2:] - f[:-2]
    peaks = (v >= 8) & (cv.dilate(v, np.ones((3, 1), "u1")) == v)
    s = cv.dilate(peaks.astype("u1"), np.ones((5, 1), "u1"))
    runs = cv.morphologyEx(s, cv.MORPH_CLOSE, np.ones((1, 4), "u1"))
    ys, xs = np.where(np.diff(np.pad(runs, ((0, 0), (1, 1))), axis=1))
    x = xs[::2]
    r = xs[1::2]
    y = ys[::2] + 1
    span = r - x
    ok = (
        (span >= 17)
        & (span < 0.85 * w)
        & (y > 0.5 * h)
        & (y > 0.9 * span)
        & (y + 0.38 * span < h)
    )
    if not ok.any():
        return
    x, r, y, span = x[ok], r[ok], y[ok], span[ok]
    u = np.linspace(-0.84, 0.84, 25)
    v = np.array([0.27, 0.18, 0.1, 0, -0.045, -0.11])
    xn = ((x + r - 1)[:, None] * 0.5 + u * span[:, None]).astype("f")
    yn = (y[:, None] + v * span[:, None]).astype("f")
    shape = (len(x), len(v), len(u))
    band = cv.remap(
        f,
        np.broadcast_to(xn[:, None], shape).reshape(-1, 25).copy(),
        np.broadcast_to(yn[:, :, None], shape).reshape(-1, 25).copy(),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(shape)
    mid = band[:, :, 6:19]
    base = mid[:, 3:].mean(2).min(1)
    road = mid[:, :3].mean((1, 2))
    sides = (band[:, 3:, :4] + band[:, 3:, -4:]).mean((1, 2)) * 0.5
    good = (road - base > 50) & (base < 60) & (sides - base > 13)
    if good.any():
        return x[good], r[good], y[good]


def _measure(a):
    """Compare edges on opposite flanks, across the aperture and down to the road."""
    a = a.astype("f")
    center = a[:, :, 10:23].mean(2)
    glass = center[:, 4:10].min(1)
    roof = center[:, 1:8].max(1) - glass
    hood = center[:, 8:14].max(1) - glass
    texture = abs(np.diff(a[:, 4:10, 10:23], axis=2)).mean((1, 2))
    # Outer rails on both sides and a discrete brightening below both tires.
    pair = np.stack([a[:, :, 1:14], a[:, :, -2:-15:-1]], 1)
    body = pair[:, :, 9:19]
    rail = np.abs(body[:, :, :, 3:] - body[:, :, :, :-3]).mean(2).max(2).min(1)
    outside = abs(np.diff(body[:, :, :, :5], axis=3)).mean((2, 3)).min(1)
    detail = abs(np.diff(pair[:, :, 8:19], axis=3)).mean((2, 3)).min(1)
    wheel = pair[:, :, 18:23, 6:10].mean(3).min(2)
    ground = pair[:, :, 23:27, 6:10].mean((2, 3))
    contact = (ground - wheel).min(1)
    # The lamps should transition together, the plate separately.
    left = a[:, :, 9:13].mean(2)
    right = a[:, :, 20:24].mean(2)
    u, v = left[:, 8:16] - left[:, 10:18], right[:, 8:16] - right[:, 10:18]
    lamps = ((abs(u + v) - abs(u - v)) * 0.5).max(1)
    mid = a[:, :, 14:19].mean(2)
    plate = mid[:, 12:19] - np.maximum(left[:, 12:19], right[:, 12:19])
    above = np.maximum(mid[:, 10:17], mid[:, 14:21]) - mid[:, 12:19]
    stamp = np.minimum(abs(plate), abs(above)).max(1)
    dx = a[:, :, 2:] - a[:, :, :-2]
    dy = a[:, 2:] - a[:, :-2]
    f = np.stack([dx[:, 12:20, 1:10], dx[:, 12:20, -10:-1]], 1)
    flank = (abs(f).mean(2) + abs(f.mean(2))).max(2).mean(1)
    vertical = dy[:, 5:21, 8:25]
    marks = abs(vertical.mean(2)).mean(1)
    contrast = abs(vertical).mean((1, 2))
    base = a[:, 18:23, 8:25].mean(2).min(1)
    road = a[:, 23:, 8:25]
    level = road.mean((1, 2))
    spread = road.std((1, 2))
    slope = abs(dx[:, 23:, 6:25]).mean((1, 2))
    ok = (
        (texture < 45)
        & (contact > 84)
        & (slope < 13)
        & (roof < 112)
        & (rail > 50)
        & (detail > 13)
    )
    return ok, [
        rail / 65,
        flank / 60,
        lamps / 50,
        texture / 16,
        contact / 85,
        stamp / 35,
        hood / 70,
        roof / 60,
        detail / 20,
        outside / 16,
        marks / 35,
        contrast / 55,
        (level - base) / (2 * spread + 45),
        level / (3 * base + 40),
        60 / (slope * 2 + 36),
    ]


def _profile(g, x, r, y):
    width = r - x
    u, v = np.meshgrid(np.arange(-16, 17), np.arange(-21, 8))
    xy = np.stack(
        [
            (x + r - 1)[:, None, None] * 0.5 + u * width[:, None, None] / 20,
            y[:, None, None] + v * width[:, None, None] / 20,
        ],
        -1,
    )
    return cv.remap(
        g,
        xy.reshape(-1, 33, 2).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(x.size, len(u), 33)


def _parts(a, x, r, y, shape):
    w = r - x
    # Estimate the aperture offset and height from paired vertical transitions.
    f = a.astype("f")
    dx = abs(f[:, 2:] - f[:, :-2])
    candidates = []
    for offset in range(-4, 5):
        u = 16 + offset
        span = f[:, u - 5 : u + 6].mean(1)
        for roof in range(2, 8):
            for sill in range(roof + 3, min(13, roof + 7)):
                score = (
                    span[roof - 1] + span[sill + 1] - 2 * span[roof : sill + 1].mean()
                )
                score += dx[roof:sill, [u - 7, u + 5]].mean() - 4 * abs(offset)
                candidates.append((score, offset, roof, sill))
    _, offset, roof, sill = max(candidates)
    top = roof - 1

    def outline(points):
        q = (np.asarray(points) - [0, 21]) * w / 20 + [(x + r) / 2, y]
        return np.clip(q, 0, shape[::-1])

    window = outline(
        [(offset - 5, roof), (offset + 5, roof), (offset + 6, sill), (offset - 6, sill)]
    )
    body = outline(
        [
            (offset - 5, top),
            (offset + 5, top),
            (offset + 7, top + 2),
            (11, sill + 1),
            (11, 19),
            (9, 21),
            (-9, 21),
            (-11, 19),
            (-11, sill + 1),
            (offset - 7, top + 2),
        ]
    )
    return [("car", body), ("windshield", window)]


def propose(gray):
    """Emit a car and its glass aperture only when the assembly is supported."""
    candidates = _runs(gray)
    if candidates is None:
        return
    x, r, y = candidates
    grid = _profile(gray, x, r, y)
    ok, levels = _measure(grid)
    votes = np.minimum([*levels, (r - x) / 30], 1.32)
    scores = votes.mean(0) + 0.12 * votes.min(0)
    kept = []
    for j in np.argsort(-scores):
        if not ok[j] or scores[j] < 1.29:
            continue
        center = np.array([(x[j] + r[j]) / 2, y[j]])
        if any(
            np.linalg.norm(center - previous) < 0.45 * (r[j] - x[j])
            for previous in kept
        ):
            continue
        kept.append(center)
        yield float(scores[j]), _parts(grid[j], x[j], r[j], y[j], gray.shape)
