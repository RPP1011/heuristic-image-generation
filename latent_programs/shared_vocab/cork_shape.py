"""Small narrow-necked bottles with a transverse label and visible foot.

A row of similar narrow objects can be a railing or letters. Ask each one
independently for the cap, both flanks, two label edges and a lower closure.
All measurements are on the unpadded grayscale working frame. The reusable
neck_shape construction takes pixel coordinates. The public output is normalized.
"""

import cv2 as cv
import numpy as np

from .neck_shape import _fit


def _template(width):
    radius = round(width * 0.54)
    pad = round(width * 0.24)
    y, x = np.mgrid[-pad : round(width * 1.97), -radius : radius + 1] / width
    span = 0.18 + 0.285 * np.clip((y - 0.86) / 0.36, 0, 1)
    mask = np.clip(np.minimum(y, span - abs(x)) * width + 0.5, 0, 1)
    return cv.GaussianBlur(mask.astype("f"), (3, 3), 0.58), radius, pad


_TEMPLATES = [(w, *_template(w)) for w in (5, 7, 9, 12, 16, 22)]


def _shoulders(gray):
    """Score a thin, capped stem widening to a cylindrical body."""
    g = gray.astype("f")
    for w, shape, radius, pad in _TEMPLATES:
        if len(g) < 3 * w or g.shape[1] < 2 * w:
            continue
        corr = -cv.matchTemplate(g, shape, cv.TM_CCOEFF_NORMED)
        corr[len(g) - round(2.6 * w) :] = 0
        y, x = np.where((corr > 0.74) & (corr == cv.dilate(corr, None)))
        if len(y):
            yield np.column_stack([x + radius, y + pad, np.full_like(y, w), corr[y, x]])


def _inspect(gray, candidates):
    x, y, w, corr = candidates.astype("f").T
    dx = np.arange(-15, 16, dtype="f") / 18
    dy = np.arange(-5, 52, dtype="f") / 10
    u, v = np.broadcast_arrays(
        x[:, None, None] + dx * w[:, None, None],
        y[:, None, None] + dy[:, None] * w[:, None, None],
    )
    sample = (
        cv.remap(
            gray,
            u.reshape(len(x), -1),
            v.reshape(len(x), -1),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(u.shape)
        .astype("f")
    )

    cap = sample[:, 3:7, 13:18] - sample[:, 5:9, 13:18]
    rim = (cap.mean(2) - 0.5 * cap.std(2)).max(1)
    center = sample[:, 6:13, 13:18].mean(2)
    left = sample[:, 6:13, 7:12]
    right = sample[:, 6:13, 19:24]
    sides = np.minimum(left.mean(2), right.mean(2)) - center
    turns = np.minimum(
        left.mean((1, 2)) - sample[:, 17:21, 9:14].mean((1, 2)),
        right.mean((1, 2)) - sample[:, 17:21, 17:22].mean((1, 2)),
    )
    good = (rim > 18) & (sides.min(1) > 12) & (sides.mean(1) > 24) & (turns > 22)
    if not good.any():
        return
    x, y, w, corr = x[good], y[good], w[good], corr[good]
    sample = sample[good]

    # Dynamic programming over three transverse edges. Every change must
    # persist across most of the width, with a visible band between edges.
    core = sample[:, :, 10:21]
    delta = core[:, 2:] - core[:, :-2]
    strength = delta.mean(2)
    d = np.sign(strength) * np.clip(abs(strength) - 0.63 * delta.std(2), 0, 90)
    t = np.arange(d.shape[1])
    starts = np.where((t >= 17) & (t <= 27), d, -1e4)
    best_start = np.maximum.accumulate(starts, axis=1)
    ends = np.where((t >= 23) & (t <= 41), np.roll(best_start, 5, axis=1) - d, -1e4)
    best_end = np.maximum.accumulate(ends, axis=1)
    heights = np.arange(31, 51)
    foot_score = (
        best_end[:, heights - 3] + d[:, heights] - 0.18 * core[:, heights + 2].std(2)
    )
    foot = heights[foot_score.argmax(1)]
    end = np.where(t <= foot[:, None] - 3, ends, -1e4).argmax(1)
    start = np.where(t <= end[:, None] - 5, starts, -1e4).argmax(1)
    i = np.arange(len(x))
    steps = np.minimum.reduce([d[i, start], -d[i, end], d[i, foot]])
    use = (
        (steps > 24)
        & (start >= 20)
        & (end - start >= 7)
        & (end - start <= 14)
        & (foot - end >= 5)
        & (y + (foot - 4) * w / 10 < len(gray))
    )
    for j in np.flatnonzero(use):
        a, b, c = start[j], end[j], foot[j]
        light = core[j, a + 3 : b + 1].mean()
        heel = core[j, b + 3 : c + 1].mean()
        shoulder = core[j, 16 : a + 1].mean()
        floor = core[j, c + 3].mean()
        if min(light - heel, light - shoulder, floor - heel) <= 26:
            continue
        # The two strongest continuous vertical edges determine the width.
        zone = sample[j, 17 : c + 1]
        edge = np.minimum(1, abs(zone[:, 4:] - zone[:, :-4]) / 28).mean(0)
        lo = 1 + edge[1:8].argmax()
        hi = 19 + edge[19:26].argmax()
        if min(edge[lo], edge[hi]) <= 0.64:
            continue
        width = np.clip((hi - lo) / 18, 0.75, 1.08) * w[j]
        top = y[j] + 0.5
        begin, finish, bottom = top + w[j] * (np.array([a, b, c]) - 4) / 10
        parts = _fit(
            x[j] + 0.5,
            top,
            width,
            top + 0.86 * w[j],
            bottom,
            (begin, finish, 0.40 * width),
        )
        yield float(corr[j] + 0.1 * min(edge[lo], edge[hi])), parts


def propose(gray):
    """Yield each measured bottle, neck and label once in unit coordinates."""
    found = []
    for rows in _shoulders(gray):
        for start in range(0, len(rows), 128):
            found.extend(_inspect(gray, rows[start : start + 128]))
    accepted = []
    for score, parts in sorted(found, key=lambda r: -r[0]):
        neck = parts[1][1]
        if any(
            np.linalg.norm(neck.mean(0) - q.mean(0))
            < 1.5 * max(np.ptp(neck[:, 0]), np.ptp(q[:, 0]))
            for q in accepted
        ):
            continue
        accepted.append(neck)
        yield score, [(role, np.clip(q / gray.shape[::-1], 0, 1)) for role, q in parts]
