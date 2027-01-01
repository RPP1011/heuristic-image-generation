"""Validate a missing member of a row using scale, alignment and fitted edges."""

from itertools import combinations, pairwise

import cv2 as cv
import numpy as np

from . import company_shape, gait_shape, stroll_shape

RULE = "upright outline supported by a row of distinct figures"


def anchors(rows, size, shape):
    """Only completed earlier figures can establish scale for subsequent figures."""
    scale = np.array(shape[::-1]) / size
    result = []
    for j, (part, q, _) in enumerate(rows):
        if part.get("role") != "person":
            continue
        children = [(a.get("role"), v) for a, v, _ in rows if a.get("parent") == j]
        if not any(role == "person_head" for role, _ in children):
            continue
        result.append(np.vstack([q] + [v for _, v in children]) * scale)
    return result


def bounds(cloud):
    w, h = np.ptp(cloud, axis=0)
    x, y = cloud.min(0)
    return x + w * 0.5, y, h


def deviation(box, group):
    """Distance to the closest compatible figure in units of visible height."""
    x, y, h = box
    best = 10.0
    for other in group:
        u, v, l = bounds(other)
        if min(h, l) <= 0:
            continue
        scale = max(l, h)
        gap = abs(x - u) / scale
        if gap < 0.18:
            continue
        best = min(best, abs(y - v) / scale + 0.6 * abs(np.log(h / l)) + 0.09 * gap)
    return best


def flank_support(image, parts):
    """Compare changes at the fitted contour with those inside the same band."""
    shapes = [q * image.shape[1::-1] for _, q in parts]
    cx, cy = shapes[1].mean(0)
    height = np.ptp(np.vstack(shapes)[:, 1])
    if height <= 0:
        return 0.0, 0.0
    mask = np.zeros((88, 88), np.uint8)
    for outline in shapes:
        q = (outline - [cx, cy]) / height * 56 + [44, 20]
        cv.fillPoly(mask, [np.int32(q * 16)], 1, shift=4)
    y, x = np.mgrid[-20:68, -44:44].astype("f")
    patch = cv.remap(
        image,
        (x * (height / 56) + cx - 0.5).astype("f"),
        (y * (height / 56) + cy - 0.5).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    patch = cv.GaussianBlur(patch, (7, 7), 1.25).astype("f")
    dx = patch[1:-1, 2:] - patch[1:-1, :-2]
    dy = patch[2:, 1:-1] - patch[:-2, 1:-1]
    mag = np.sqrt((dx * dx + dy * dy).sum(-1))
    d = (
        cv.distanceTransform(1 - mask, cv.DIST_L2, 5)
        - cv.distanceTransform(mask, cv.DIST_L2, 5)
    )[1:-1, 1:-1]

    def support(band):
        edge = mag[band & (abs(d) <= 3)]
        inside = mag[band & (d < -3)]
        if min(len(edge), len(inside)) == 0:
            return 0.0
        return float(edge.mean() / (inside.mean() + 4))

    y = y[1:-1, 1:-1]
    return support(np.ones_like(d, dtype=bool)), support((y >= 24) & (y < 43))


def alignment(windows, scores, j):
    """Several separated, weaker windows must agree on scale and head level."""
    x, t, h = windows[j, 2:5]
    gap = abs(windows[:, 2] - x) / h
    close = np.hypot((windows[:, 3] - t) / h, np.log(windows[:, 4] / h)) + 0.1 * gap
    other = (gap > 0.2) & (close < 0.65)
    # Multiple scales on one edge are one witness. A large horizontal gap
    # also breaks a row, even when the head levels happen to coincide.
    for indices in combinations(np.flatnonzero(other), 3):
        if sum(scores[k] > 0 for k in indices) < 2:
            continue
        row = sorted((windows[k, 2], windows[k, 4]) for k in (*indices, j))
        # At a row end the silhouette lacks a witness on one side.
        # Require independent support for its stance in that case.
        if x in (row[0][0], row[-1][0]) and windows[j, 7] < 0.75:
            continue
        if all(0.2 * min(a, b) < u - v < max(a, b) for (v, a), (u, b) in pairwise(row)):
            return True
    return False


def unobstructed(rows, size, shape, parts):
    """A mostly hidden projection cannot explain an observed upright edge."""
    blockers = rows[gait_shape.insertion_index(rows) :]
    if not blockers:
        return True
    mask = np.zeros(shape, np.uint8)
    scale = np.asarray(shape[::-1]) * 16
    for _, q in parts:
        cv.fillPoly(mask, [np.int32(np.rint(q * scale))], 1, shift=4)
    area = cv.countNonZero(mask)
    for _, q, _ in blockers:
        cv.fillPoly(mask, [np.int32(np.rint(np.asarray(q) * scale / size))], 0, shift=4)
    return area > 0 and cv.countNonZero(mask) >= 0.75 * area


def detect(image, shape, rows, size, windows, *, allow_weak=True):
    if not len(windows):
        return []
    group = anchors(rows, size, shape)
    scores = stroll_shape.score(windows)
    result = []
    for j, c in enumerate(windows):
        if scores[j] < 0.5 or c[4] > 0.67 * shape[0] or c[1] <= 0.20:
            continue
        distance = deviation(c[2:5], group)
        strong = len(group) >= 2 and distance < 0.65
        weak = (
            allow_weak
            and not group
            and scores[j] >= 2.55
            and c[19] > -1.25
            and c[7] > -0.75
            and c[13] < 1
            and c[4] < 0.6 * shape[0]
            and alignment(windows, scores, j)
        )
        if not (strong or weak):
            continue
        parts = stroll_shape.parts(image, shape, c)
        if company_shape.covered(rows, size, parts):
            continue
        full, lower = flank_support(image, parts)
        if lower < 0.85 or full < 0.8:
            continue
        if strong:
            fitted = bounds(np.vstack([v for _, v in parts]) * shape[::-1])
            cost = 0.5 * (distance + deviation(fitted, group))
            value = (
                min(3.5, scores[j])
                + 0.8 * c[5]
                + 0.75 * c[1]
                + 2 * min(1.5, lower)
                + min(1.4, full)
                - 5 * cost
            )
            if value < 4.9:
                continue
        else:
            value = scores[j]
        if not unobstructed(rows, size, shape, parts):
            continue
        result.append(
            (
                float(value),
                parts,
                {
                    "support": "existing people" if strong else "aligned windows",
                    "contour": round(full, 4),
                    "lower": round(lower, 4),
                },
            )
        )
    return sorted(result, key=lambda a: -a[0])


def insert(rows, size, found, *, trace=False):
    return gait_shape.insert(rows, size, found, trace=trace, rule=RULE)
