"""Detect rows of upright bottles on a shelf from three or more visible necks.

A cap must interrupt the field above it and leave a gap on both sides.
The pitch between nearby caps sets the scale for inspecting the shoulders,
body and shared lower edge. Repeating vertical bars alone cannot qualify.
The input is the same 160-pixel grayscale working frame as bottle_shape.
"""

import cv2 as cv
import numpy as np

from . import bottle_shape


def groups(gray):
    """Three similar ridge starts with supported upper and left/right edges."""
    g = gray.astype("f")
    found = []
    for r in (1, 2, 3, 4, 5):
        height = r * 2
        width = r if r % 2 else r - 1
        bar = cv.boxFilter(g, -1, (width, height), anchor=(width // 2, 0))
        above = cv.boxFilter(g, -1, (width, r), anchor=(width // 2, r - 1))
        side = np.minimum(np.roll(bar, r, axis=1), np.roll(bar, -r, axis=1)) - bar
        top = np.roll(above, 1, axis=0) - bar
        m = np.minimum(top, side)
        vote = m + 0.25 * np.minimum(side + top, 120)
        sel = (m > 11) & (vote >= cv.dilate(vote, np.ones((3, 3), "u1")))
        sel[:r, :] = False
        sel[-r * 5 :, :] = False
        sel[:, :r] = False
        sel[:, -r:] = False
        y, x = np.where(sel)
        if len(y) < 3:
            continue
        dx = x[:, None] - x
        link = (
            (dx >= max(3, 1.6 * r))
            & (dx <= 3.55 * r)
            & (abs(y[:, None] - y) <= r * 1.17)
        )
        ai, bi = np.where(link)
        i, j = np.where(bi[:, None] == ai)
        if not len(i):
            continue
        l, b, m = bi[j], bi[i], ai[i]
        spacing = (x[m] - x[l]) / 2
        keep = (abs(x[l] + x[m] - 2 * x[b]) < 0.36 * spacing) & (
            abs(y[l] + y[m] - 2 * y[b]) < 0.46 * spacing
        )
        if not keep.any():
            continue
        z = np.column_stack([l, b, m])[keep]
        found.append(np.column_stack((x[z], y[z], vote[y[z], x[z]])))
    if found:
        return np.vstack(found)
    return np.empty((0, 9))


def extract(g, a):
    x, y, _ = np.hsplit(a, 3)
    d = (x[:, 2:3] - x[:, 0:1]) / 2
    tilt = ((y[:, 2:3] - y[:, 0:1]) / (2 * d)).clip(-0.20, 0.20)
    slopes = np.stack([np.zeros_like(tilt), -tilt], 1)
    us = np.arange(-5, 6) * 0.1
    vs = np.arange(-3, 40)[:, None] * 0.125
    n = len(x)
    sx = (
        x[:, None, :, None, None]
        + (us + vs * slopes[:, :, :, None, None]) * d[:, :, None, None, None]
    )
    sy = y[:, None, :, None, None] - 0.5 + vs * d[:, :, None, None, None]
    q = (
        cv.remap(
            g,
            sx.reshape(n, -1).astype("f"),
            np.broadcast_to(sy, sx.shape).reshape(n, -1).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(sx.shape)
        .astype("f")
    )
    return q


def stats(q):
    im = q.reshape(-1, 3, 43, 11)

    def left(img):
        return img[:, :, :, :2].mean((2, 3))

    def right(img):
        return img[:, :, :, -2:].mean((2, 3))

    def core(img):
        return img[:, :, :, 4:7].mean((2, 3))

    def low(z):
        return z.mean(1) * 0.6 + z.min(1) * 0.4

    def high(z):
        return z.mean(1) * 0.6 + z.max(1) * 0.4

    bg = im[:, :, :3, 2:9].mean((2, 3))
    neck = im[:, :, 4:8]
    val = core(neck)
    den = np.maximum(bg - val, 15)
    z = ((bg[:, :, None, None] - im) / den[:, :, None, None]).clip(-1, 2)
    line = z[:, :, 4:8]
    d = core(line) - np.maximum(left(line), right(line))
    noise = high(z[:, :, :3, 2:9].std((2, 3)))
    stem = high(line[:, :, :, 4:7].std((2, 3)))
    env = low(d)

    # tube profile and turn of the shoulders
    def band(a):
        return np.stack(
            [a[:, :, :, 1:4].mean((2, 3)), a[:, :, :, 7:10].mean((2, 3))], 2
        )

    side = band(line)
    # The shoulder moves outwards from neck, often into two edges crossing at the pitch midpoint.
    turns = []
    for band2 in [z[:, :, 9:12], z[:, :, 12:17], z[:, :, 15:20]]:
        turns.append(
            ((core(line) - core(band2))[:, :, None] + band(band2) - side).mean(2)
        )
    flare = np.stack(turns, 2).max(2)
    body = z[:, :, 15:25]
    spread = core(body) - np.maximum(left(body), right(body))
    # require independent lower closure with quiet strip beneath it
    foot = z[:, :, 18:-4, 2:9].mean(3) - z[:, :, 22:, 2:9].mean(3)
    clean = z[:, :, 22:, 1:10].std(3)
    quality = foot.clip(0, 1).mean(1) - clean.mean(1) * 0.32
    L = (quality.argmax(1) + 17) / 8
    flat = quality.max(1)
    corr = abs(z[:, 1:, 4:11] - z[:, :-1, 4:11]).mean((1, 2, 3))
    return np.stack(
        [
            env,
            noise,
            stem,
            low(flare),
            low(spread),
            low(core(body)),
            flat,
            L,
            corr,
            high(abs(core(line) - core(z[:, :, 10:14]))),
            high(body[:, :, :, 4:7].std((2, 3))),
            low(core(line)),
        ],
        1,
    )


def accepted(features):
    """Separate touching bottles from those with individually visible flanks."""
    (
        edge,
        noise,
        roughness,
        flare,
        flank,
        body,
        closure,
        length,
        difference,
        step,
        variation,
        contrast,
    ) = features.T
    separate = (flank > 0.15) & (variation < 0.22)
    # When the bodies touch, require a stronger turn away from the neck.
    # A paper band can reverse the two flank contrasts together.
    touching = (
        (flare > 0.47)
        # Without a visible flank, require the dark central stem to persist
        # through the shoulder. Repeated window and key rows can end here.
        & (step < 1 / 3)
        & (flank < 0.15)
        & (flank > -0.50)
        & ((variation < 0.23) | (flank < -0.20))
    )
    return (
        (edge > 0.43)
        & (noise < 0.21)
        & (roughness < 0.29)
        & (flare > 0.31)
        & (closure > 0.55)
        & (length > 2.25)
        & (difference < 0.29)
        & (contrast > 0.8)
        & (step < 0.45)
        & (body > 0.48)
        & (body < 1.28)
        & (separate | touching)
    )


def _families(shape, rows, features):
    passed = np.flatnonzero(accepted(features))
    candidates = []
    for j in passed:
        loc = rows[j // 2]
        width = (loc[2] - loc[0]) / 2
        lean = np.clip((loc[3] - loc[5]) / (2 * width), -0.20, 0.20) if j % 2 else 0.0
        edge, _, _, flare, _, _, closure, length, *_ = features[j]
        confidence = float(min(1, (edge + flare + closure) / 3))
        for x, y in zip(loc[:3], loc[3:6]):
            candidates.append((confidence, x + 0.5, float(y), width, length, lean))
    used = []
    for fit, x, y, d, length, lean in sorted(candidates, reverse=True):
        if any(
            abs(x - u) < 0.6 * max(d, r) and abs(y - v) < max(d, r) for u, v, r in used
        ):
            continue
        used.append((x, y, d))
        levels = d * np.array([0, 0.64, 1.06, length - 0.08, length])
        center = np.column_stack([x + lean * levels, y + levels])
        radius = np.column_stack(
            [d * np.array([0.20, 0.20, 0.47, 0.47, 0.4]), np.zeros(5)]
        )

        def outline(n, center=center, radius=radius):
            left = (center - radius)[:n]
            right = (center + radius)[:n]
            return np.clip(np.vstack([left, right[::-1]]), 0, shape[::-1])

        yield fit, [("bottle", outline(5)), ("bottle_neck", outline(2))]


def propose(gray):
    """Yield separate editable roots. Only measured neck positions are emitted."""
    rows = groups(gray)
    if len(rows):
        features = np.vstack(
            [stats(extract(gray, rows[i : i + 128])) for i in range(0, len(rows), 128)]
        )
        yield from _families(gray.shape, rows, features)


def combined(gray):
    """Preserve richer isolated fits when both searches claim one neck."""
    earlier = []
    for candidate in bottle_shape.propose(gray):
        earlier.append(candidate[1][1][1])
        yield candidate
    for score, parts in propose(gray):
        neck = parts[1][1]
        if not any(
            np.linalg.norm(neck.mean(0) - other.mean(0))
            < max(np.ptp(neck[:, 0]), np.ptp(other[:, 0]))
            for other in earlier
        ):
            yield score, parts
