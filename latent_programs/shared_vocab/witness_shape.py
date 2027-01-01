"""Test unclaimed upright silhouettes as members of a group, in camera coordinates."""

import cv2 as cv
import numpy as np

from . import (
    company_shape,
    figure_shape,
    gait_shape,
    near_shape,
    peer_shape,
    profile_shape,
    stroll_shape,
)
from .object_shapes import duplicate_person

RULE = "separate upright silhouettes with compatible head and foot levels"


def check(g, box):
    """Revisit the predicted crown, checking its attachment down to the feet."""
    x, y, h = box
    d = h / 7.1
    c = np.array([x, y + d * 0.64])
    a, b = profile_shape.tables()
    weights = b + 0.35 * a
    scale = d / 10
    origin = c - scale * np.array([18, 14]) - 0.5
    patch = cv.warpAffine(
        g,
        np.array([[scale, 0, origin[0]], [0, scale, origin[1]]]),
        (37, 37),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REPLICATE,
    )
    field = profile_shape.field(patch)
    votes = cv.matchTemplate(field, weights, cv.TM_CCORR)
    yy, xx = np.indices(votes.shape)
    cost = ((xx - 3) ** 2 + (yy - 3) ** 2) * 0.026
    k, l = np.unravel_index(np.argmax(votes - cost), votes.shape)
    q = field[k : k + 13, l : l + 13] * weights
    peaks = np.array(
        [
            [
                votes[k, l],
                *(c + np.array([l - 3, k - 3]) * d / 5),
                d,
                q[:4].sum(),
                q[4:7].sum(),
                q[7:].sum(),
            ]
        ]
    )
    m = gait_shape.describe(g, peaks)
    a = figure_shape.features(peaks, m, figure_shape.describe(g, peaks))
    figure = near_shape.evaluate(a, figure_shape.rules())[0]
    upright = near_shape.evaluate(
        near_shape.describe(g, box[None]), near_shape.parameters()
    )[0]
    return float(figure + 0.4 * upright + 0.55 * m[0, 7] + 0.4 * a[0, 6])


def support(target, established, others):
    """Each distinct horizontal site contributes at most one witness."""
    x, t, h = target
    known = 0
    sites = []
    for anchored, group in [(True, established), (False, others)]:
        for u, v, height in group:
            gap = abs(u - x) / h
            if height <= 0 or not 0.24 < gap < 3.4:
                continue
            distance = abs(v - t) / h + 0.6 * abs(np.log(height / h))
            if distance >= 0.45:
                continue
            if anchored and distance + 0.08 * gap < 0.35:
                known += 1
            if all(abs(u - center) > 0.2 * h for center in sites):
                sites.append(u)
    return len(sites), known


def detect(image, shape, rows, size, windows, *, control=False):
    if image is None or not len(windows):
        return []
    established = [peer_shape.bounds(q) for q in peer_shape.anchors(rows, size, shape)]
    scores = stroll_shape.score(windows)
    others = windows[scores > 1, 2:5]
    result = []
    # Test visibility in exactly the order used for the final insertion.
    start = gait_shape.insertion_index(rows, scenery=True)
    g = None
    for z, a in zip(scores, windows, strict=True):
        if z < 2.4:
            continue
        count, known = support(a[2:5], established, others)
        if count < 2:
            continue
        parts = stroll_shape.parts(image, shape, a)
        if duplicate_person(rows, parts[1][1] * size) or company_shape.covered(
            rows, size, parts
        ):
            continue
        if not peer_shape.unobstructed(rows[start:], size, shape, parts):
            continue
        value = None
        if not known:
            if g is None:
                g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
            scale = np.array(g.shape[::-1]) / shape[::-1]
            value = check(g, a[2:5] * scale[[0, 1, 1]])
            if not control and value < 0:
                continue
        result.append(
            (
                float(z),
                parts,
                {"witnesses": count, "established": bool(known), "recheck": value},
            )
        )
    return sorted(result, key=lambda t: -t[0])


def insert(rows, size, proposals, *, trace=False):
    return gait_shape.insert(
        rows, size, proposals, trace=trace, rule=RULE, scenery=True
    )
