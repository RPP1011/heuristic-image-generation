"""Look for a row of stove controls between a continuous lip and lower panel.

The knobs are evidence for a candidate appliance front. No assumptions are
made about the size of an oven below it or the objects on the cooktop.
Coordinates are in a 160-pixel grayscale frame.
"""

import cv2 as cv
import numpy as np


def _rays(n):
    theta = np.arange(n) * 2 * np.pi / n
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def _read(g, points):
    return cv.remap(
        g, points.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


def _rows(g, smooth, signal, polarity):
    """Predict both outer knobs from a central pair and refit through all four."""
    strength = polarity * signal
    y, x = np.nonzero(
        (cv.dilate(strength, np.ones((5, 5), "u1")) == strength) & (strength > 26)
    )
    if len(x) < 4:
        return
    xy = np.column_stack([x, y]).astype("f")
    points = xy[:, None, None, :] + np.array([2.6, 3.5])[None, :, None, None] * _rays(
        12
    )
    ring = _read(g, points.reshape(-1, 12, 2)).reshape(-1, 2, 12)
    radial = polarity * (smooth[y, x, None, None] - ring)
    strength = radial.mean(2)
    compact = (
        (strength > 33)
        & (ring.std(2) < 0.45 * strength)
        & (radial.min(2) > 0.12 * strength)
    )
    xy = xy[compact.any(1)]
    if len(xy) < 4:
        return
    dx, dy = (xy[None] - xy[:, None]).transpose(2, 0, 1)
    i, j = np.nonzero((dx >= 5) & (dx <= 20) & (abs(dy) < 0.60 * dx))
    if not len(i):
        return
    d = xy[j] - xy[i]

    def nearest(target):
        return ((target[:, None] - xy[None]) ** 2).sum(2).argmin(1)

    q = xy[np.stack([nearest(xy[i] - d), i, j, nearest(xy[j] + d)], axis=1)]
    d = (q[:, 3] - q[:, 0]) * 0.3 + (q[:, 2] - q[:, 1]) * 0.1
    c = q.mean(1)
    error = (
        ((q - (c[:, None] + d[:, None] * (np.arange(4) - 1.5)[None, :, None])) ** 2)
        .sum(2)
        .max(1)
    )
    keep = (
        (error < np.maximum(1.1, (d**2).sum(1) * 0.105**2))
        & (q[:, 0, 0] > 2)
        & (q[:, 3, 0] < g.shape[1] - 3)
    )
    yield from zip(q[keep], d[keep], c[keep])


def _knobs(g, q, d, polarity):
    """Check the outline of each knob relative to the common spacing."""
    width = np.linalg.norm(d)
    x, y = np.meshgrid(np.arange(-4, 5) / 10, np.arange(-3, 4) / 10)
    template = x[..., None] * d + y[..., None] * [0, width]
    tiles = polarity * _read(
        g, (q[:, None, None] + template).reshape(-1, 9, 2)
    ).reshape(4, 7, 9)
    tiles -= tiles.mean((1, 2), keepdims=True)
    tiles /= np.maximum(0.1, tiles.std((1, 2), keepdims=True))
    center = tiles[:, 2:5, 3:6].mean((1, 2))
    flanks = tiles[:, :, [0, 1, 7, 8]].mean((1, 2))
    if min(center - flanks) < 1.7:
        return
    corr = tiles.reshape(4, -1) @ tiles.reshape(4, -1).T / 63
    if corr.min() < 0.32:
        return
    # Measure the half-height radius in each direction. This excludes
    # extended lines and rectangular cells in an otherwise regular row.
    ring = q[:, None, None, :] + np.arange(0.06, 0.43, 0.04)[
        None, :, None, None
    ] * width * _rays(20)
    val = polarity * _read(g, ring.reshape(-1, 20, 2)).reshape(4, -1, 20)
    core = val[:, 0].mean(1)
    outer = val[:, -2:].mean((1, 2))
    edge = (val > ((core + outer) * 0.5)[:, None, None]).sum(1) * 0.04 + 0.04
    if edge.mean() > 0.23 or edge.std(1).mean() > 0.075 or val[:, -3:].std() > 20:
        return
    return float(corr.mean()), edge.mean(1) * width


def _panel(g, d, c, polarity):
    """Find parallel upper and lower edges in units of the dial spacing."""
    width = np.linalg.norm(d)
    x, y = np.meshgrid(np.arange(-18, 19) / 10, np.arange(-14, 36) / 10)
    pts = c + x[..., None] * d + y[..., None] * [0, width]
    block = polarity * _read(g, pts)
    # A second row of buttons below the first suggests a keypad.
    if block[16:20].std(1).mean() > 12:
        return
    step = np.clip((block[2:] - block[:-2]) / 35, -1, 1).mean(1)
    above = 2 + np.argmin(step[2:10])
    below = 17 + np.argmax(step[17:28])
    closure = -step[max(24, below + 3) :].min()
    if -step[above] < 0.60 or step[below] < 0.60 or closure < 0.38:
        return
    # Follow both measured edges beyond the outer controls. Stop at the
    # first substantial interruption so a neighboring appliance stays free.
    widths = np.arange(2, 3.31, 0.1)
    y0 = (above - 13) * width / 10
    y1 = (below - 13) * width / 10
    offsets = np.array(
        [y0 - 0.12 * width, y0 + 0.12 * width, y1 - 0.12 * width, y1 + 0.12 * width]
    )

    def end(sign):
        line = c + sign * d * widths[:, None]
        samples = polarity * _read(g, line + offsets[:, None, None] * [0, 1])
        support = np.minimum(samples[0] - samples[1], samples[3] - samples[2])
        return line[np.argmax(np.r_[support[1:] < 15, True])]

    left, right = end(-1), end(1)
    panel = np.array([left + [0, y0], right + [0, y0], right + [0, y1], left + [0, y1]])
    return float((step[below] - step[above] + closure) / 3), panel


def propose(gray):
    """Yield the visible control strip with individually positioned knobs."""
    g = gray.astype("f")
    smooth = cv.GaussianBlur(g, (3, 3), 0.64)
    signal = smooth - cv.GaussianBlur(g, (11, 11), 2.15)
    hits = []
    for sign in (1, -1):
        for q, d, c in _rows(g, smooth, signal, sign):
            knobs = _knobs(g, q, d, sign)
            if knobs is None:
                continue
            support = _panel(g, d, c, sign)
            if support is None:
                continue
            score, radii = knobs
            strength, poly = support
            hits.append(((score + strength) * 0.5, q, radii, poly))

    def clip(p):
        return np.clip(p + 0.5, 0, gray.shape[::-1])

    # Overlapping runs of four controls can be observations of the same strip.
    # Merge only runs with two shared knobs, preserving distinct centers.
    runs = []
    for score, q, radii, poly in sorted(hits, key=lambda item: -item[0]):
        for _, knobs, outlines in runs:
            shared = (
                np.linalg.norm(np.array(list(knobs))[:, None] - q, axis=2).min(0) < 2
            )
            if shared.sum() >= 2:
                knobs.update((tuple(p), r) for p, r in zip(q[~shared], radii[~shared]))
                outlines.append(poly)
                break
        else:
            runs.append((score, dict(zip(map(tuple, q), radii)), [poly]))
    for score, knobs, outlines in runs:
        hull = cv.convexHull(np.vstack(outlines).astype("f"))[:, 0]
        if len(hull) > 12:
            continue
        parts = [("control_panel", clip(hull))]
        parts.extend(
            ("stove_knob", clip(p + r * _rays(8))) for p, r in sorted(knobs.items())
        )
        yield score, parts
