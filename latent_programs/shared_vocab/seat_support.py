"""Experiment with seat beams joined to two legs with visible feet and an upper backrail."""

import cv2 as cv
import numpy as np


def beams(g):
    lines = cv.createLineSegmentDetector(1).detect(g)[0]
    if lines is None:
        return np.empty((0, 4))
    lines = lines.reshape(-1, 4)
    lines = lines[np.abs(lines[:, 2] - lines[:, 0]) > 15]
    lines = lines[
        abs(lines[:, 3] - lines[:, 1]) < 0.37 * abs(lines[:, 2] - lines[:, 0])
    ]
    lines = lines[lines[:, 1] > np.abs(lines[:, 2] - lines[:, 0]) * 0.52]
    lines = lines[lines[:, 1] < g.shape[0] - np.abs(lines[:, 2] - lines[:, 0]) * 0.44]
    lines = (
        lines[lines[:, 0] < lines[:, 2]].tolist()
        + lines[lines[:, 0] > lines[:, 2]][:, [2, 3, 0, 1]].tolist()
    )
    return np.array(lines).reshape(-1, 4)


def sample(g, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        g,
        x.reshape(len(x), -1).astype("f"),
        y.reshape(len(y), -1).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(x.shape)


def poles(g):
    """Fit opposing edge pairs near each end of every putative seat.

    Return support, outward offset, lean, diameter and signed contrast on
    each side. All linear dimensions are measured in seat widths.
    """
    lines = beams(g)
    if not len(lines):
        return
    x, y, r, b = lines.T
    w = r - x
    a = cv.GaussianBlur(g.astype("f"), (3, 3), 0.55)
    dx = cv.Sobel(a, cv.CV_32F, 1, 0) / 8
    offset, slope, diam = np.array(
        np.meshgrid(
            np.linspace(-0.2, 0.12, 6), np.arange(-0.18, 0.33, 0.075), [0.08, 0.15]
        )
    ).reshape(3, -1, 1)
    t = np.linspace(0.07, 0.84, 14)[None, :]
    answers = []
    for side, u, v in [(-1, x, y), (1, r, b)]:
        xx = u[:, None, None] + side * w[:, None, None] * (offset + slope * t)
        yy = v[:, None, None] + w[:, None, None] * t
        arm = np.maximum(1, w[:, None, None] * diam * 0.5)
        left = sample(dx, xx - arm, yy)
        right = sample(dx, xx + arm, yy)
        polarity = np.sign((left - right).mean(2, keepdims=True))
        strong = np.minimum((polarity * left) > 3, (-polarity * right) > 3)
        support = strong.mean(2) * 0.64 + 0.36 * (
            np.maximum(polarity * left, -polarity * right) > 6
        ).mean(2)
        k = support.argmax(1)
        answers.append(
            (
                support.max(1),
                offset[k, 0],
                slope[k, 0],
                diam[k, 0],
                polarity[np.arange(len(k)), k, 0],
            )
        )
    for line, l, r in zip(lines, zip(*answers[0]), zip(*answers[1])):
        yield line, l, r


def support(g, line, left, right):
    """Maximize the two foot termination scores jointly, penalizing unequal lengths."""
    x, y, r, b = line
    w = r - x
    levels = np.linspace(0.14, 1.5, 60)
    # find joint end height where both legs are followed by open floor
    paths = []
    for sign, u, v, side in [(-1, x, y, left), (1, r, b, right)]:
        _, ofs, lean, diam, pol = side
        yy = v + w * levels
        xx = u + sign * w * (ofs + lean * levels)
        h = max(1.8, w * diam)
        profile = sample(
            g, xx[None, :] + h * np.arange(-1, 1.01, 0.25)[:, None], yy[None, :]
        )
        middle = profile[3:6].mean(0)
        outer = np.stack([profile[:2].mean(0), profile[-2:].mean(0)])
        both = (middle - outer) * pol
        paths.append(both.min(0))
    trace = np.stack(paths)
    cuts = np.arange(12, 50, 1)
    gap = w * levels[cuts]
    foot = []
    for j, (sign, u, v, side) in enumerate([(-1, x, y, left), (1, r, b, right)]):
        _, ofs, lean, diam, pol = side
        yy = v + gap
        xx = u + sign * w * (ofs + lean * levels[cuts])
        h = max(1.8, w * diam)
        above = sample(g, xx[:, None], yy[:, None] - h * np.linspace(0.1, 0.8, 6))
        below = sample(g, xx[:, None], yy[:, None] + h * np.linspace(0.15, 1, 6))
        coverage = np.cumsum(trace[j] > 8)[cuts] / (cuts + 1)
        post = np.cumsum(trace[j] > 8)
        interruption = 1 - (post[cuts + 9] - post[cuts]) / 9
        contrast = (above.mean(1) - below.mean(1)) * pol
        valid = yy + h < len(g)
        foot.append(
            (coverage * (0.25 + interruption * 0.75) * np.clip(contrast / 20, 0, 1))
            * valid
        )
    first, second = np.stack(foot)
    val = first[:, None] + second[None, :] - 0.03 * abs(cuts[:, None] - cuts[None, :])
    i, j = np.unravel_index(val.argmax(), val.shape)
    return first[i], second[j], levels[cuts[i]], levels[cuts[j]]


def back(g, line):
    x, y, r, b = line
    w = r - x
    dx = cv.Sobel(g, cv.CV_32F, 1, 0) / 8
    dy = cv.Sobel(g, cv.CV_32F, 0, 1) / 8
    # Rectified backrest, variable setback and angle, with terminating top edge
    a, tilt, h = np.array(
        np.meshgrid(
            np.linspace(-0.23, 0.23, 7),
            np.linspace(-0.3, 0.3, 9),
            np.linspace(0.6, 1.38, 18),
        )
    ).reshape(3, -1, 1)
    t = np.linspace(0.05, 0.95, 18)[None, :]

    def evidence(v):
        return np.maximum((v > 4).mean(1), (v < -4).mean(1))

    left = evidence(sample(dx, x + w * (a + tilt * t), y - w * h * t))
    right = evidence(sample(dx, r + w * (a + tilt * t), b - w * h * t))
    top = evidence(sample(dy, x + w * (a + tilt + t), y - w * h + (b - y) * t))
    val = np.minimum(top, (left + right) / 2)
    k = val.argmax()
    shift = w * a[k, 0]
    u = shift + w * tilt[k, 0]
    v = w * h[k, 0]
    return val[k], np.array(
        [[x + shift, y], [r + shift, b], [r + u, b - v], [x + u, y - v]]
    )


def propose(gray160):
    """Yield scored parts in pixel coordinates from an unpadded uint8 gray frame.

    Assumes both feet are in view. A slatted back is represented by its envelope,
    so the back polygon can include gaps between slats.
    """
    g = cv.GaussianBlur(gray160.astype("f"), (3, 3), 0.45)
    for line, left, right in poles(gray160):
        if (
            min(left[0], right[0]) < 0.4
            or left[-1] != right[-1]
            or left[2] + right[2] < -0.11
        ):
            continue
        s, t, d, e = support(g, line, left, right)
        feet = 0.55 * min(s, t) + 0.225 * (s + t)
        if feet < 0.75 or min(d, e) < 0.55 or abs(d - e) > 0.23:
            continue
        top, rect = back(g, line)
        if top < 0.6:
            continue
        x, y, r, b = line
        w = r - x
        seat = np.array([[x, y], [r, b], [r, b - 0.1 * w], [x, y - 0.1 * w]])
        parts = [("chair", seat), ("chair_back", rect)]
        floors = []
        for sign, u, v, side, depth in [(-1, x, y, left, d), (1, r, b, right, e)]:
            _, ofs, lean, diam, _ = side
            p = u + sign * w * ofs
            q = p + sign * w * lean * depth
            z = v + w * depth
            radius = 0.5 * w * diam
            # Require open ground immediately beneath at least one visible foot.
            ground = sample(
                g,
                q + w * np.linspace(-0.13, 0.13, 9)[None, :],
                z + w * np.linspace(0.06, 0.18, 7)[:, None],
            )
            floors.append(ground.std())
            parts.append(
                (
                    "chair_leg",
                    np.array(
                        [
                            [p - radius, v],
                            [p + radius, v],
                            [q + radius, z],
                            [q - radius, z],
                        ]
                    ),
                )
            )
        if min(floors) > 15:
            continue
        yield (
            float(0.5 * (top + feet)),
            [(role, poly.clip([0, 0], g.shape[::-1])) for role, poly in parts],
        )
