"""Recover small upright figures using distinct, simultaneous stance votes.

A good neighbor can be either another image peak or a previously accepted body
with its own head. No figure proposed in this pass becomes an anchor.
"""

import cv2 as cv
import numpy as np

from . import company_shape, gait_shape, peer_shape
from . import near_shape as ns
from . import stroll_shape as st

RULE = "distinct upright silhouette in a group at compatible scale"


def windows(v, shape):
    """Collapse competing scales before looking for separated neighbors."""
    if not len(v):
        return
    score, x, t, h = v.T
    ok = (
        (score > 0.08)
        & (t >= -0.08 * h)
        & (t + h <= shape[0] + 0.07 * h)
        & (h < 0.88 * shape[0])
        & (x > 0.08 * h)
        & (x < shape[1] - 0.08 * h)
    )
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return
    picked = []
    for i in idx:
        if not any(
            abs(x[i] - x[j]) < 0.18 * max(h[i], h[j])
            and abs(t[i] - t[j]) < 0.23 * max(h[i], h[j])
            for j in picked
        ):
            picked.append(i)
    a = v[picked]
    s, x, t, h = a.T
    dist = np.sqrt(h[:, None] * h)
    gap = abs(x[:, None] - x) / dist
    disagreement = np.hypot(
        abs(t[:, None] - t) / dist, 0.7 * abs(np.log(h[:, None] / h))
    )
    near = (gap > 0.19) & (gap < 3.0) & (disagreement + 0.055 * gap < 0.51)
    strength = np.where(
        near, np.clip(s[:, None] + s - 0.4 * disagreement - 0.10 * gap, 0, 1.5), 0
    )
    group = strength.max(1) + 0.10 * strength.sum(1)
    keep = np.flatnonzero((group > 0.58) & (s > 0.1))
    if len(keep) < 2:
        return
    others = []
    for j in keep:
        i = picked[j]
        r, u, y, d = v.T
        support = (
            (abs(u - x[j]) < h[j] * 0.105)
            & (abs(y + 0.5 * d - t[j] - 0.5 * h[j]) < 0.166 * h[j])
            & (np.minimum(d, h[j]) > 0.62 * np.maximum(d, h[j]))
            & (d != h[j])
        )
        other = r[support].max(initial=-0.8)
        others.append([i, s[j], x[j], t[j], h[j], other, near[j].sum()])
    return np.array(others)


def measurements(gray, v):
    """Append the local crown, rail and stance measurements to the body vote."""
    a = windows(v, gray.shape)
    if a is None:
        return
    z = ns.evaluate(ns.describe(gray, a[:, 2:5]), ns.parameters())
    tx = []
    for c in a:
        x, t, h = c[2:5]
        tx.append(st.feature(gray, x, t, h))
    q = np.column_stack([a, np.array(tx), z])
    return q


def group(a):
    """Discount neighbors by crown height, scale mismatch and separation."""
    z = st.score(a)
    s = z + 0.8 * a[:, 1] + 0.35 * a[:, 5] + 0.36 * a[:, 12]
    x, y, h = a[:, 2:5].T
    gap = abs(x[:, None] - x) / np.sqrt(h[:, None] * h)
    level = abs(y[:, None] - y) / np.sqrt(h[:, None] * h)
    cost = np.hypot(level, 0.8 * np.log(h[:, None] / h)) + 0.10 * gap
    ok = (gap > 0.205) & (gap < 2.5) & (cost < 0.59)
    value = np.where(ok, s[None, :] - 1.7 * cost, -100)
    return s, value.max(1), np.sum(value > 1.2, axis=1)


def choose(a, shape, anchors):
    s, w, n = group(a)
    for j, c in enumerate(a):
        if c[4] > 0.70 * shape[0] or s[j] < 1.22 or c[1] < 0.18:
            continue
        d = peer_shape.deviation(c[2:5], anchors)
        tight = d < 0.36
        medium = d < 0.59
        seed = (
            s[j] + w[j] >= 6.35
            and s[j] > 2.0
            and w[j] > 1.6
            and c[12] > 0.10
            and c[15] < 0.60
            and c[4] < 0.65 * shape[0]
            and c[19] > -2
            and max(s[j], w[j]) > 4.5
        )
        carry = (
            medium
            and s[j] + 0.5 * min(5, max(0.0, w[j])) - 2 * d > 1.05
            and (tight or s[j] > 2.2 or n[j] >= 2)
        )
        if seed or carry:
            yield s[j], j, carry, w[j]


def from_measurements(gray, image, a, rows, size):
    """Fit contours only after agreement. Reject conflicts with earlier people."""
    if a is None or len(a) < 2:
        return []
    anchors = peer_shape.anchors(rows, size, gray.shape)
    found = []
    for confidence, j, anchored, witness in choose(a, gray.shape, anchors):
        parts = st.parts(image, gray.shape, a[j])
        if company_shape.covered(rows, size, parts):
            continue
        full, lower = peer_shape.flank_support(image, parts)
        if full < 0.76 or lower < 0.70:
            continue
        info = {
            "support": "prior figure" if anchored else "paired silhouettes",
            "body_vote": round(float(a[j, 1]), 4),
            "crown_vote": round(float(a[j, 8]), 4),
            "contour": round(full, 4),
            "lower": round(lower, 4),
        }
        if witness > -100:
            info["neighbor_vote"] = round(float(witness), 4)
        found.append((float(confidence), parts, RULE, info))
    return sorted(found, key=lambda x: -x[0])


def detect(gray, image=None, *, rows=(), size=None):
    """Use the same thumbnail frame for the scan, neighborhood and final fit."""
    if min(gray.shape) < 24:
        return []
    if size is None:
        size = np.asarray(gray.shape[::-1])
    if image is None:
        image = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    elif image.shape[:2] != gray.shape:
        image = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    peaks = st.peaks(image, gray.shape[::-1])
    return from_measurements(gray, image, measurements(gray, peaks), rows, size)


def insert(rows, size, offers, *, trace=False):
    """Check overlap at the measured head."""
    found = [(score, parts, details) for score, parts, _, details in offers]
    return gait_shape.insert(rows, size, found, rule=RULE, trace=trace, scenery=True)


def refine(rows, size, gray, rgb=None, *, trace=False):
    offers = detect(gray, rgb, rows=rows, size=size)
    return insert(rows, size, offers, trace=trace)
