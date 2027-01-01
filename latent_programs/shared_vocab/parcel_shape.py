"""Look for a raised box with a printed strip on an exposed face.

The back edge and two uprights are line hypotheses. Both projected faces
must have support on every edge, including their common fold. Printing is
inferred from repeated short crosswise marks, without identifying letters.
Only frontal views with the upper face visible are tested.
"""

import cv2 as cv
import numpy as np


def _aligned(lines, axis):
    order = lines[:, 0, axis] > lines[:, 1, axis]
    lines[order] = lines[order, ::-1]
    return lines


def _frames(gray):
    """Predict a shared fold from two vertical edges and the rear edge."""
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD, 0.9).detect(gray)[0]
    if lines is None:
        return
    lines = lines.reshape(-1, 2, 2)
    dx, dy = abs(lines[:, 1] - lines[:, 0]).T
    uprights = _aligned(lines[(dx < 0.32 * dy) & (dy > 11)], 1)
    spans = _aligned(lines[(dy < 0.45 * dx) & (dx > 12)], 0)
    if len(uprights) < 2 or not len(spans):
        return
    height = uprights[:, 1, 1] - uprights[:, 0, 1]
    tilt = (uprights[:, 1, 0] - uprights[:, 0, 0]) / height
    x, y = uprights[:, 0].T
    foot = uprights[:, 1, 0]
    width = x[None] - x[:, None]
    drop = y[None] - y[:, None]
    h = np.minimum(height[:, None], height[None])
    parallel = (
        (width > 18)
        & (width < 115)
        & (abs(foot[None] - foot[:, None] - width) < 0.20 * width)
    )
    parallel &= (abs(drop) < 0.36 * width) & (h > 0.34 * width) & (h < 2.1 * width)
    parallel &= abs(tilt[:, None] - tilt[None]) < 0.2
    i, j = np.nonzero(parallel)
    if not len(i):
        return

    left, right = uprights[i], uprights[j]
    w = width[i, j, None]
    slope = drop[i, j, None] / w
    u, v = (left[:, 0, None] + right[:, 0, None]).transpose(2, 0, 1) / 2
    length = spans[:, 1, 0] - spans[:, 0, 0]
    lean = (spans[:, 1, 1] - spans[:, 0, 1]) / length
    sx, sy = spans.mean(1).T
    rise = v - sy + (sx - u) * slope
    good = (length > 0.55 * w) & (length < 0.97 * w) & (abs(lean - slope) < 0.17)
    good &= (
        (rise > 0.15 * w)
        & (rise < 0.95 * w)
        & (abs(sx - u) < 0.55 * w)
        & (abs(sx - u) < 0.8 * rise + 0.10 * w)
    )
    for k, span in zip(*np.nonzero(good)):
        p = np.array(
            [
                left[k, 0],
                right[k, 0],
                right[k, 1],
                left[k, 1],
                spans[span, 1],
                spans[span, 0],
            ]
        )
        right_y, left_y = p[2, 1], p[3, 1]
        size = w[k, 0]
        # One upright can continue past the base. Clip it only if a measured
        # transverse segment connects it to the shorter side's endpoint.
        if abs((p[1, 1] - p[0, 1]) - (right_y - left_y)) > 0.22 * size:
            idx = 2 if right_y > left_y else 3
            x0, y0 = p[5 - idx]
            x1, y1 = p[idx]
            matching = (
                (length > 0.35 * size)
                & (length < 1.15 * size)
                & (abs(sy + (x0 - sx) * lean - y0) < 0.14 * size)
            )
            matching &= (abs(sx - u[k, 0]) < 0.45 * size) & (np.abs(lean) < 0.30)
            if not matching.any():
                continue
            j = (length * matching).argmax()
            target = sy[j] + (x1 - sx[j]) * lean[j]
            if target > y1 or abs(target - y0) > 0.35 * size:
                continue
            top = p[3 - idx]
            p[idx] = top + (p[idx] - top) * (target - top[1]) / (y1 - top[1])
        yield p


def _read(g, xy):
    return cv.remap(
        g,
        xy.reshape(-1, xy.shape[-2], 2).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(xy.shape[:-1])


def _geometry(p):
    # The sides must turn at the fold. A flat rectangle divided horizontally
    # has near-zero turn and is a common window or appliance false alarm.
    back = p[5:3:-1] - p[:2]
    front = p[3:1:-1] - p[:2]
    length = np.linalg.norm(back, axis=1)
    turn = (back[:, 0] * front[:, 1] - back[:, 1] * front[:, 0]) / (
        length * np.linalg.norm(front, axis=1)
    )
    return (
        length.min() > 0.64 * length.max()
        and abs(turn).max() > 0.2
        and cv.isContourConvex(p[[0, 5, 4, 1, 2, 3]])
    )


def _supported(g, frames):
    """Sample parallel cuts on both sides of all seven proposed edges."""
    origins = frames[:, [0, 5, 4, 1, 2, 3, 0]]
    d = frames[:, [5, 4, 1, 2, 3, 0, 1]] - origins
    normal = np.stack([-d[:, :, 1], d[:, :, 0]], axis=-1) / np.linalg.norm(
        d, axis=2, keepdims=True
    )
    along = (
        origins[:, :, None] + d[:, :, None] * np.linspace(0.09, 0.91, 21)[None, :, None]
    )
    step = np.clip(np.linalg.norm(d[:, 6], axis=1) * 0.028, 0.88, 2)
    samples = (
        along[:, :, None]
        + normal[:, :, None, None]
        * step[:, None, None, None, None]
        * np.arange(-5, 6)[None, None, :, None, None]
    )
    val = _read(g, samples)
    jump = np.clip((val[:, :, 2:] - val[:, :, :-2]) / 40, -1, 1)
    signed = jump.mean(3)
    score = 0.70 * abs(signed) + 0.30 * abs(jump).mean(3)
    score = score[:, :, 1:8] - np.abs(np.arange(-3, 4)) * 0.04
    edge = score.max(2)
    flow = np.take_along_axis(signed, score.argmax(2)[..., None] + 1, axis=2)[:, :, 0]
    top = abs(flow[:, :3].mean(1))
    front = abs(flow[:, 3:6].mean(1))
    valid = (
        (top > 0.46) & (front > 0.46) & (abs(flow[:, 6]) > 0.4) & (edge.min(1) > 0.28)
    )
    for idx in np.flatnonzero(valid):
        yield float(0.5 * edge[idx].mean() + 0.5 * edge[idx].min()), frames[idx]


def _project(p, x, y):
    near = (1 - x)[..., None] * p[0] + x[..., None] * p[1]
    far = (1 - x)[..., None] * p[3] + x[..., None] * p[2]
    return (1 - y)[..., None] * near + y[..., None] * far


def _strip(face):
    """Locate a narrow column of repeated transitions on otherwise quiet paper."""
    middle = face[3:-3, 3:-3]
    lines = cv.GaussianBlur(middle, (5, 1), 0.96)
    gradient = lines[2:] - lines[:-2]
    strength = np.minimum(abs(gradient), 40).mean(0)
    center = np.argmax(strength[5:-5]) + 5
    peak = strength[center]
    other = strength[abs(np.arange(len(strength)) - center) > 7].mean()
    if peak < 7 or peak < 2.3 * other:
        return
    local = gradient[:, center]
    indices = np.flatnonzero(abs(local) > 12)
    turns = np.count_nonzero(np.diff(np.sign(local[indices])))
    if turns < 5 or indices[-1] - indices[0] < 18:
        return
    # Measure the extent of the column before padding for the clear margin.
    blank = np.flatnonzero(strength < peak * 0.6)
    lo = max(blank[blank < center], default=-1) + 1
    hi = min(blank[blank > center], default=len(strength)) - 1
    if hi - lo > 10:
        return
    # Keypad borders and window divisions can carry short repeated marks.
    # Require lateral margins and an end visible within the face, or much
    # quieter flanks if printing reaches both ends.
    top, bottom = indices[0] + 1, indices[-1] + 7
    if lo < 4 or hi >= len(strength) - 4:
        return
    if top < 5 and bottom > 42 and peak < 5 * other:
        return
    x = np.array([lo + 1, hi + 5, hi + 5, lo + 1]) / 47
    y = np.array([top, top, bottom, bottom]) / 47
    return float(min(1.0, turns / 8) * min(1.0, peak / 14)), x, y


def propose(gray):
    """Return the visible parcel, upper flap and strip of printed marks."""
    g = gray.astype("f")
    candidates = [p for p in _frames(gray) if _geometry(p)]
    accepted = []
    for start in range(0, len(candidates), 64):
        for score, p in _supported(g, np.array(candidates[start : start + 64])):
            x, y = np.meshgrid(np.arange(48) / 47, np.arange(48) / 47)
            face = _read(g, _project(p, x, y))
            for axis in (0, 1):
                strip = _strip(face if axis == 0 else face.T)
                if strip is None:
                    continue
                quality, u, v = strip
                label = _project(p, u, v) if axis == 0 else _project(p, v, u)
                accepted.append((score * 0.75 + quality * 0.25, p, label))
    centers = []
    for score, p, label in sorted(accepted, key=lambda item: -item[0]):
        c = p[:4].mean(0)
        if any(
            np.linalg.norm(c - center) < 0.45 * np.linalg.norm(p[0] - p[1])
            for center in centers
        ):
            continue
        centers.append(c)
        yield (
            score,
            [
                ("parcel", p[[0, 5, 4, 1, 2, 3]] + 0.5),
                ("parcel_flap", p[[0, 5, 4, 1]] + 0.5),
                ("shipping_label", label + 0.5),
            ],
        )
