"""Detect sloping rows by testing caps and shoulders before comparing their pitch."""

import cv2 as cv
import numpy as np


def _caps(channel):
    img = channel.astype("f")
    rows = []
    for width in (3, 4, 5, 6, 8, 10):
        h = max(2, round(width * 0.58))
        core = width // 2 | 1
        a = cv.boxFilter(img, -1, (core, h), anchor=(core // 2, 0))
        off = round(0.83 * width)
        l, r, t = np.roll(a, off, 1) - a, np.roll(a, -off, 1) - a, np.roll(a, h, 0) - a
        evidence = np.minimum(np.minimum(l, r), t)
        s = evidence + 0.16 * (l + r + t)
        use = (evidence >= 38) & (
            s == cv.dilate(s, np.ones((h * 2 + 1, off * 2 + 1), "u1"))
        )
        use[:h] = False
        use[-3 * width :] = False
        use[:, : 2 * width] = False
        use[:, -2 * width :] = False
        y, x = np.where(use)
        if not len(x):
            continue
        ix = (y, x)
        rows.append(
            np.column_stack([x, y, np.full_like(x, width), s[ix], l[ix], r[ix], t[ix]])
        )
    return np.vstack([np.empty((0, 7)), *rows])


def _triples(a):
    # Same scale, near-uniform pitch in the cap line. Allow foreshortening.
    for w in np.unique(a[:, 2]):
        b = a[a[:, 2] == w]
        if len(b) < 3 or len(b) > 170:
            continue
        x, y = b[:, :2].T
        dx = x[None, :] - x[:, None]
        dy = y[None, :] - y[:, None]
        left, right = np.where(
            (dx >= 1.48 * w) & (dx <= 3.2 * w) & (np.abs(dy) <= 0.46 * dx)
        )
        if len(left) < 2:
            continue
        i, j = np.where(right[:, None] == left[None, :])
        if not len(i):
            continue
        q = b[np.column_stack([left[i], right[i], right[j]])]
        pitch = np.diff(q[:, :, 0], axis=1)
        line = np.diff(q[:, :, 1], axis=1) / pitch
        use = (np.abs(np.diff(line).ravel()) < 0.18) & (
            pitch.min(1) > 0.72 * pitch.max(1)
        )
        if np.any(use):
            yield q[use]


def _sample(rgb, t):
    x, y = t[:, :, 0], t[:, :, 1]
    pitch = (x[:, 2] - x[:, 0]) * 0.5
    slope = (y[:, 2] - y[:, 0]) / (2 * pitch)
    # The shelf can slope without all of its occupants leaning that far.
    lean = -0.45 * slope
    u, v = np.meshgrid(np.arange(-6, 7) / 10, np.arange(-4, 45) / 10)
    xx = x[:, :, None] + pitch[:, None, None] * (
        u.ravel() + lean[:, None, None] * v.ravel()
    )
    yy = y[:, :, None] + pitch[:, None, None] * v.ravel()
    return (
        cv.remap(
            rgb,
            xx.astype("f").reshape(-1, u.size),
            yy.astype("f").reshape(-1, u.size),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(x), 3, *u.shape, 3)
        .astype("f")
    )


def _features(a):
    cap = a[:, :, 4:7, 5:8].mean((2, 3))
    spread = np.linalg.norm(np.ptp(cap, axis=1), axis=1)
    texture = a[:, :, 4:7, 5:8].std((2, 3)).max((1, 2))
    g = a.min(-1)
    inner = g[:, :, :, 4:9]
    center = inner.mean(3)
    side = np.stack([g[:, :, :, 2:4].mean(3), g[:, :, :, 9:11].mean(3)], 3)
    air = center[:, :, :3].mean(2)
    top = cap.min(2)
    flanks = side[:, :, 4:7].mean(2)
    edge = np.minimum(flanks.min(2), air) - top
    flare = flanks[:, :, None] - side[:, :, 8:20]
    jump = flare.min(3)
    widening = jump.max(2)
    body = air - center[:, :, 10:21].mean(2)
    # Find a shelf boundary under the three centers and refine each foot.
    grad = inner[:, :, 25:] - inner[:, :, 22:-3]
    edge_y = grad.mean(3) - 0.2 * grad.std(3)
    around = np.lib.stride_tricks.sliding_window_view(edge_y, 3, axis=-1)
    support = around.max(3)
    quality = support.mean(1) + 0.5 * support.min(1)
    k = quality.argmax(1)
    sel = around[np.arange(len(k)), :, k]
    heights = (sel.argmax(2) + k[:, None] + 19) / 10
    base = sel.max(2)
    # Repeated cap material is persuasive only when the individual body
    # boundaries still exist and when adjacent interiors differ.
    contents = a[:, :, 11:19, 4:9].mean((2, 3))
    contrast = np.linalg.norm(np.diff(contents, axis=1), axis=2).min(1)
    outer = a[:, :, 10:21, [0, -1]].mean(2)
    walls = np.linalg.norm(outer - contents[:, :, None, :], axis=3)
    keep = (
        (spread < 36)
        & (spread < 0.72 * contrast)
        & (texture < 40)
        & (edge.min(1) > 32)
        & (widening.min(1) > 22)
        & (body.min(1) > 30)
        # A window line returns to the exterior across the whole column
        # before the lower edge of a train. Require a continuous shoulder.
        & ((air - center[:, :, 8:17].max(2)).min(1) > 12)
        & (base.min(1) > 20)
        & (contrast > 20)
        & (walls.min((1, 2)) > 18)
    )
    for i in np.flatnonzero(keep):
        # Find the first widening event, not the darkest markings on the body.
        step = (jump[i] > 0.55 * widening[i, :, None]).argmax(1)
        shoulder_depth = (step + 4) / 10
        closure = g[i, :, 4:7].mean(1) < (top[i] + 0.5 * edge[i])[:, None]
        radius = np.clip(closure.sum(1) * 0.05, 0.13, 0.33)
        transition = np.linalg.norm(np.diff(a[i, :, 5:11, 5:8].mean(2), axis=1), axis=2)
        cap_depth = (transition.argmax(1) + 1.5) / 10
        strength = (base[i].min() + edge[i].min() + widening[i].min()) / (
            1 + texture[i]
        )
        yield (
            i,
            float(strength),
            heights[i],
            shoulder_depth,
            radius,
            np.minimum(cap_depth, shoulder_depth),
        )


def _parts(row, pitch, lean, depth, shoulder, radius, cap, size):
    u, v = row[:2]

    # Estimate the visible half-width from pitch for touching vessels.
    def polygon(levels, radii):
        y = np.array(levels) * pitch
        x = u + 0.5 + lean * y
        off = np.array(radii) * pitch
        return np.clip(
            np.column_stack([np.r_[x - off, (x + off)[::-1]], np.r_[y, y[::-1]] + v])
            / size,
            0,
            1,
        )

    neck = max(cap, shoulder - 0.24)
    body = polygon(
        [0, neck, max(shoulder, neck + 0.11), depth - 0.12, depth],
        [radius, 0.85 * radius, 0.45, 0.45, 0.37],
    )
    lid = polygon([0, cap], [radius, radius])
    return [("bottle", body), ("bottle_cap", lid)]


def detect(gray, image=None):
    """Recover capped groups with touching, distinguishable bodies."""
    if image is None:
        return []
    if image.shape[:2] != gray.shape:
        image = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    caps = _caps(image.min(2))
    proposals = []
    for triples in _triples(caps):
        for start in range(0, len(triples), 32):
            t = triples[start : start + 32]
            for i, strength, *values in _features(_sample(image, t)):
                q = t[i]
                pitch = (q[2, 0] - q[0, 0]) * 0.5
                lean = -0.45 * (q[2, 1] - q[0, 1]) / (2 * pitch)
                for row, spec in zip(q, zip(*values)):
                    parts = _parts(row, pitch, lean, *spec, gray.shape[::-1])
                    proposals.append(
                        (
                            strength,
                            parts,
                            "aligned closures, bilateral flares and a shared shelf edge",
                            {"pitch": float(pitch)},
                        )
                    )
    kept = []
    for offer in sorted(proposals, key=lambda x: -x[0]):
        q = offer[1][1][1]
        if any(
            np.linalg.norm(q.mean(0) - p[1][1][1].mean(0)) < np.ptp(q[:, 0])
            for p in kept
        ):
            continue
        kept.append(offer)
    return kept
