"""Infer adjacent upper wall surfaces where a room corner disappears behind an edge.

Work on the unpadded 160-pixel luminance frame. A straight crease needs a
transverse edge at its foot, continuous exposed surfaces on both sides and
a transition into detail below it. A change in brightness alone is
insufficient. Furniture and partitions can share this geometry.
"""

from typing import NamedTuple

import cv2 as cv
import numpy as np


class _Corner(NamedTuple):
    x: float
    slope: float
    depth: float
    left: float
    right: float
    score: float


def _junctions(gray):
    """Top-originating verticals that end at a long crossing segment."""
    h, w = gray.shape
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return
    lines = lines.reshape(-1, 4).astype(float)
    x, y, u, v = lines.T
    dx, dy = abs(x - u), abs(y - v)
    upright = (
        (np.minimum(y, v) < 0.05 * h)
        & (dy >= max(14, 0.20 * h))
        & (np.maximum(y, v) < 0.82 * h)
        & (dx < 0.22 * dy)
        & (np.minimum(x, u) > 0.10 * w)
        & (np.maximum(x, u) < 0.90 * w)
    )
    across = (dy < 0.55 * dx) & (dx > 0.11 * w)
    if not (upright.any() and across.any()):
        return
    l, t, r, b = lines[across].T
    tilt = (b - t) / (r - l)
    for x, y, a, end in lines[upright]:
        if y > end:
            x, a, y, end = a, x, end, y
        slope = (a - x) / (end - y)
        # Stay close to the measured segment, even when its extrapolated
        # line would pass through the foot of the seam.
        delta = t + (a - l) * tilt - end
        gap = np.maximum(np.minimum(l, r) - a, a - np.maximum(l, r))
        error = np.maximum(abs(delta), gap)
        i = error.argmin()
        if error[i] <= 7:
            yield x - slope * y, slope, end, end + delta[i], error[i]


def _support(gray, spread, junction):
    """Reject rods, repeated stripes and narrow interruptions in clutter."""
    h, w = gray.shape
    x, slope, end, foot, error = junction
    y = np.arange(int(end * 0.88))[:, None]
    axis = np.rint(x + slope * y).astype(int)

    def sample(field, offsets):
        return field[y, np.clip(axis + offsets, 0, w - 1)]

    # Reject local stripes. The change must persist away from the edge.
    delta = sample(gray, [-5, -4, -3]).mean(1) - sample(gray, [3, 4, 5]).mean(1)
    polarity = max((delta > 6).mean(), (delta < -6).mean())
    if polarity < 0.80:
        return None
    widths, flat = [], []
    for sign, available in ((-1, x), (1, w - x)):
        # Follow each surface outwards until a second sustained break.
        profile = sample(spread, sign * np.arange(3, w))
        smooth = (profile < 10).mean(0)
        coverage = smooth[: round(w * 0.16) - 2].mean()
        if coverage < 0.82:
            return None
        breaks = np.flatnonzero((smooth[:-1] + smooth[1:]) / 2 < 0.53)
        width = min(available, breaks[0] + 3 if len(breaks) else w)
        if width < 0.14 * w:
            return None
        widths.append(width)
        flat.append(coverage)
    if sum(widths) < 0.55 * w:
        return None
    # An exposed wall gives way to more structured material below.
    a = x + end * slope
    below = spread[
        int(end + 5) : int(end + 0.21 * h),
        max(0, round(a - 0.28 * w)) : round(a + 0.28 * w),
    ]
    if not below.size or (below > 18).mean() < 0.08:
        return None
    score = (sum(flat) + polarity + (1 - error / 8)) / 4
    return _Corner(x + 0.5, slope, foot + 0.5, *widths, float(score))


def _seams(gray, spread):
    # Weak seams can disappear during line extraction. Repeat with local
    # contrast amplified and check both passes in the original image.
    detail = cv.addWeighted(gray, 3, cv.GaussianBlur(gray, (11, 11), 2.4), -3, 128)
    candidates = []
    for field in (gray, detail):
        for junction in _junctions(field):
            c = _support(gray, spread, junction)
            if c is not None:
                candidates.append(c)
    seams = []
    for c in sorted(candidates, key=lambda c: -c.score):
        if all(abs(c.x - q.x) >= 0.14 * gray.shape[1] for q in seams):
            seams.append(c)
    return sorted(seams, key=lambda c: c.x)


def _planes(seams, spread):
    """Merge shared surfaces between two corners and follow the lower contour."""
    h, w = spread.shape
    intervals = []
    for c in seams:
        x = c.x
        left = max(0, x - c.left)
        right = min(w, x + c.right)
        if intervals and intervals[-1][1] >= left:
            a, _, first, _ = intervals.pop()
            intervals.append((a, x, first, c))
        else:
            intervals.append((left, x, None, c))
        intervals.append((x, right, c, None))
    for a, b, left, right in intervals:
        supports = [corner for corner in (left, right) if corner is not None]
        depth = sum(c.depth for c in supports) / len(supports)
        # Estimate where the upper field ends in strips, ignoring isolated
        # edges above the supporting junction (e.g. a wall decoration).
        edges = np.linspace(a, b, 6)
        top = round(0.55 * depth)
        bottom = min(h, round(1.35 * depth))
        heights = []
        for start, stop in zip(edges[:-1], edges[1:]):
            patch = spread[top:bottom, round(start) : round(stop)]
            busy = np.flatnonzero((patch > 14).mean(1) > 0.48)
            heights.append(min(h, top + busy[0] + 1) if len(busy) else depth)
        lx, ly = (a + left.slope * left.depth, left.depth) if left else (a, heights[0])
        rx, ry = (
            (b + right.slope * right.depth, right.depth)
            if right else (b, heights[-1])
        )
        if rx <= lx:
            continue
        poly = [[a, 0], [b, 0], [rx, ry]]
        centers = (edges[:-1] + edges[1:]) / 2
        for center, height in zip(centers[::-1], heights[::-1]):
            if lx + 2 < center < rx - 2:
                poly.append([center, height])
        poly.append([lx, ly])
        score = min(c.score for c in supports)
        yield score, np.clip(np.array(poly, float), 0, [w, h])


def propose(gray):
    """Yield independent wall pieces, preserving the shared corner in each outline."""
    if min(gray.shape) < 36:
        return
    smooth = cv.GaussianBlur(gray, (3, 3), 0.6)
    spread = cv.dilate(smooth, None) - cv.erode(smooth, None)
    for score, polygon in _planes(_seams(gray, spread), spread):
        yield score, [("wall", polygon)]
