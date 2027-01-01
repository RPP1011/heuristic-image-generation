"""A side-view car and two independently measured wheels at a common scale.

Use hub-to-tire contrast and the surface beneath each wheel to seed the axle.
The only input is the unpadded 160-pixel luminance image.
"""

import cv2 as cv
import numpy as np


def _axles(gray):
    f = gray.astype("f")
    h, w = gray.shape
    candidates = []
    for r in (2, 3, 4, 5, 7, 9, 12):
        if h < 6 * r or w < 9 * r:
            continue
        # A light hub surrounded by a darker tire. Test the road separately.
        k = 2 * int(0.32 * r) + 1
        center = f if k == 1 else cv.blur(f, (k, k))
        size = 2 * r + 1
        local = cv.blur(f, (size, size))
        score = center - local
        s = cv.dilate(score, np.ones((size, size), "u1"))
        y, x = np.where((score >= 12) & (score == s) & (local < 118))
        ok = (
            (x > 1.8 * r)
            & (x < w - 1 - 1.8 * r)
            & (y > max(0.36 * h, r * 3))
            & (y + 3.5 * r < h)
        )
        x, y = x[ok], y[ok]
        if len(x) < 2:
            continue
        d = round(0.72 * r)
        ring = np.stack(
            [
                f[y + v, x + u]
                for u, v in (
                    (r, 0),
                    (-r, 0),
                    (0, r),
                    (0, -r),
                    (d, d),
                    (d, -d),
                    (-d, d),
                    (-d, -d),
                )
            ],
            1,
        )
        level = ring.mean(1)
        hub = f[y, x]
        ground = f[y + int(1.55 * r), x]
        ok = (
            (level < 85)
            & (hub - level > 20)
            & (ground - level > 8)
            & ((hub[:, None] - ring > 10).sum(1) >= 6)
        )
        x, y = x[ok], y[ok]
        if len(x) < 2:
            continue
        dist = x[None, :] - x[:, None]
        slope = y[None, :] - y[:, None]
        i, j = np.where(
            (dist >= max(15, 6.6 * r))
            & (dist <= 10.5 * r)
            & (abs(slope) < 0.145 * dist)
        )
        if len(i):
            candidates.append(
                np.stack([x[i], y[i], x[j], y[j], np.full(len(i), r)], axis=1)
            )
    if candidates:
        return np.vstack(candidates)


def _sample(g, p):
    # Normalize orientation and width using the sloping axle. Height gets
    # a second scale from the observed radius to allow for foreshortening.
    x, y, u, v, r = p.astype("f").T
    step = (u - x) / 16
    radius = (step * 2 + r) * 0.5
    a = np.linspace(-1, 1, 35)
    b = np.arange(-16, 10)
    horizontal = np.broadcast_to(
        (x + u)[:, None, None] / 2 + step[:, None, None] * 17 * a[None, None, :],
        (len(r), len(b), len(a)),
    )
    vertical = (
        (y + v)[:, None, None] / 2
        + (v - y)[:, None, None] * (17.0 / 16) * a[None, None, :]
        + radius[:, None, None] / 2 * b[None, :, None]
    )
    return cv.remap(
        g,
        horizontal.reshape(-1, len(a)).astype("f"),
        vertical.reshape(-1, len(a)).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(len(r), len(b), len(a))


def _evidence(grid):
    g = grid.astype("f")
    pair = np.stack([g[:, :, 3:16], g[:, :, 31:18:-1]], axis=1)
    # Paired hub/rubber transitions persist in the aligned frame.
    y, x = np.mgrid[-16:10, -6:7]
    rr = np.hypot(y, x)
    ring = pair[:, :, (rr > 1.6) & (rr < 2.6)]
    hubs = pair[:, :, rr <= 1.2].mean(2)
    tone = ring.mean(2)
    symmetry = abs(hubs[:, 0] - hubs[:, 1])
    cover = (hubs[:, :, None] - ring > 12).mean(2).min(1)
    hub_contrast = (hubs - tone).min(1)
    # A continuous low-variation side panel and a shadow that stops
    # just past both wheels. This helps distinguish rails and truck bodies.
    side = g[:, 13:17, 12:23]
    straight = side.std(2).mean(1)
    smooth = abs(np.diff(side, axis=2)).mean((1, 2))
    mid = g[:, 15:19, 13:22].min(1).mean(1)
    ends = pair[:, :, 15:19, :3].mean((1, 2, 3)) - mid
    rough = abs(np.diff(pair[:, :, 14:19, :8], axis=3)).mean((2, 3)).min(1)
    belt = g[:, 10:15, 13:22].mean(2).max(1) - g[:, 15:19, 13:22].mean(2).min(1)
    # Glass and roof, level road immediately below and road texture.
    windows = g[:, 8:12, 11:24]
    swing = windows.std((1, 2))
    pillar = abs(np.diff(windows, axis=2)).mean((1, 2))
    roof = g[:, 4:9, 11:24].mean(2).max(1) - windows.mean(2).min(1)
    road = g[:, 20:25, 5:30]
    noise = road.std((1, 2))
    lines = abs(np.diff(g[:, 21:24, 5:30], axis=2)).mean((1, 2))
    return np.stack(
        [
            hub_contrast,
            cover,
            symmetry,
            straight,
            smooth,
            ends,
            rough,
            belt,
            swing,
            pillar,
            roof,
            noise,
            lines,
        ],
        1,
    )


def _accepted(features):
    (
        hub_contrast,
        cover,
        symmetry,
        straight,
        smooth,
        ends,
        rough,
        belt,
        swing,
        pillar,
        roof,
        noise,
        lines,
    ) = features.T
    return (
        (hub_contrast >= 27)
        & (cover >= 0.67)
        & (symmetry < 30)
        & (straight < 16)
        & (smooth < 10)
        & (ends > 25)
        & (rough > 13)
        & (belt > 19)
        & (swing > 10)
        & (swing < 55)
        & (pillar > 6)
        & (roof > 9)
        & (noise < 29)
        & (lines < 6)
    )


def _parts(p, grid, shape):
    x, y, u, v, r = p
    step = (u - x) / 16
    radius = (2 * step + r) * 0.5
    f = grid.astype("f")
    # Choose the roof break across the cabin. Side endpoints are fit on
    # either side of the tires, allowing for an asymmetric overhang.
    roof = abs(np.diff(f[:, 11:24], axis=0)[4:10].mean(1))
    top = 4.5 + np.argmax(roof)
    sides = abs(np.diff(f[12:17], axis=1)).mean(0)
    left = np.argmax(sides[:7]) + 0.5
    right = np.argmax(sides[-7:]) + 27.5
    cuts = np.array(
        [
            (left, 16),
            (left, 13.5),
            (5.5, 11.5),
            (9, 11),
            (13, top),
            (21, top),
            (25, 11),
            (28.5, 11.5),
            (right, 13.5),
            (right, 16),
            (26, 17),
            (8, 17),
        ]
    )
    a = (cuts[:, 0] - 9) / 16
    outline = np.column_stack(
        [
            x + 0.5 + (u - x) * a,
            y + 0.5 + (v - y) * a + (cuts[:, 1] - 16) * radius * 0.5,
        ]
    )
    angle = np.arange(12) * np.pi / 6
    wheel = np.column_stack([np.cos(angle), np.sin(angle)]) * radius
    return [
        ("car", outline.clip(0, shape[::-1])),
        ("wheel", wheel + [x + 0.5, y + 0.5]),
        ("wheel", wheel + [u + 0.5, v + 0.5]),
    ]


def _supported(grid):
    # Pavement must be visible below *both* tire contacts, including
    # when an unrelated pair of highlights happens to be aligned.
    pair = np.stack([grid[:, 3:16], grid[:, 31:18:-1]]).astype("f")
    pad = pair[:, 20:24, 3:10].mean((1, 2))
    foot = pair[:, 16:19, 4:9].min(1).mean(1)
    return np.min(pad - foot) > 25


def _assemble(g, p, features):
    indices = np.flatnonzero(_accepted(features))
    scores = features[:, 0] * features[:, 1]
    kept = []
    for j in indices[np.argsort(-scores[indices])]:
        pair = p[j, :4].reshape(2, 2)
        if any(np.linalg.norm(pair - prev, axis=1).min() < p[j, 4] for prev in kept):
            continue
        grid = _sample(g, p[j : j + 1])[0]
        if not _supported(grid):
            continue
        kept.append(pair)
        yield float(scores[j]), _parts(p[j], grid, g.shape)


def propose(gray):
    """Emit a scored car polygon followed by its two wheel polygons.

    Coordinates are pixels relative to the unpadded frame. The score is
    the weaker hub contrast weighted by tire coverage, in intensity units.
    """
    p = _axles(gray)
    if p is None:
        return
    # OpenCV limits remap output dimensions, including on highly repetitive images.
    features = np.concatenate(
        [_evidence(_sample(gray, p[j : j + 1000])) for j in range(0, len(p), 1000)]
    )
    yield from _assemble(gray, p, features)
