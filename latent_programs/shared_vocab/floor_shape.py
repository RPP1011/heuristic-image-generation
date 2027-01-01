"""Infer exposed floor from the feet of upright structures in a room.

Search the unpadded grayscale image for a transverse base with a receding
side, or two receding bases ending at a common upright. An individual
edge, even a strong horizontal one, cannot identify the support. Trace
only the measured span and its open foreground. These are estimates of
the supporting surface, which may pass behind a foreground object.
"""

import cv2 as cv
import numpy as np


class _Segments:
    """Measurements shared by the two junction tests."""

    def __init__(self, lines, shape):
        self.h, self.w = shape
        x, y, u, v = lines.T
        self.dx = abs(u - x)
        self.dy = abs(v - y)
        self.length = np.hypot(self.dx, self.dy)
        self.left = np.minimum(x, u)
        self.right = np.maximum(x, u)
        self.top = np.minimum(y, v)
        self.bottom = np.maximum(y, v)
        self.foot = np.where(y < v, u, x)
        self.head = np.where(y < v, x, u)
        self.x = (x + u) / 2
        self.y = (y + v) / 2
        self.slope = (v - y) / np.where(self.dx > 0.01, u - x, 0.01)

    def upright(self, tolerance=0.24, fraction=0.12):
        return (self.dy >= fraction * self.h) & (self.dx < tolerance * self.dy)


def _sides(s, x, y, slope, left, right):
    """Follow downward extensions at the two ends of a back edge."""
    sl = s.slope
    meets = abs(s.top - y - slope * (s.head - x)) < 7
    below = s.y - y - slope * (s.x - x) >= 5
    rays = meets & below & (s.dy > 10) & (abs(sl) > 0.3) & (abs(sl) < 6)
    low = [left, right]
    for k, (sign, at) in enumerate(((-1, left), (1, right))):
        hits = np.flatnonzero(rays & (abs(s.head - at) < 12) & (sl * sign > 0))
        if len(hits):
            j = hits[s.dy[hits].argmax()]
            if s.dy[j] > 0.10 * s.h:
                # Do not extend a short edge indefinitely.
                travel = min(s.h - s.top[j], 1.5 * s.dy[j])
                low[k] = np.clip(s.head[j] + travel / sl[j], 0, s.w)
    return low


def _back(s):
    """Several vertical edges end at a joined base with an outward return."""
    h, w = s.h, s.w
    upright = s.upright(0.25)
    if upright.sum() < 2:
        return
    for i in np.flatnonzero(
        (s.dx > 0.11 * w) & (abs(s.slope) < 0.25) & (s.y > 0.42 * h) & (s.y < 0.88 * h)
    ):
        x, y, slope = s.x[i], s.y[i], s.slope[i]
        offset = s.y - y - slope * (s.x - x)
        parallel = abs(s.slope - slope)
        base = (abs(offset) < 4.5) & (s.dx > 9) & (parallel < 0.10)
        width = s.dx[base].sum()
        if width < 0.30 * w:
            continue
        left, right = s.left[base].min(), s.right[base].max()
        if right - left < 0.25 * w:
            continue
        joint = abs(s.bottom - y - slope * (s.foot - x)) < 7
        posts = upright & (s.foot > left - 10) & (s.foot < right + 10) & joint
        if posts.sum() < 2 or np.ptp(s.foot[posts]) < 0.24 * w:
            continue
        height = s.dy[posts].sum()
        if height < 0.8 * h or s.dy[posts].max() < 0.18 * h:
            continue
        # More structure above the posts than in the continuing plane.
        rails = (
            (offset < -0.15 * h)
            & (offset > -0.62 * h)
            & (s.dx > 12)
            & (parallel < 0.12)
            & (s.right > left)
            & (s.left < right)
        )
        if s.dx[rails].sum() < 0.4 * w or s.dy[upright & (offset < 0)].sum() < 2 * h:
            continue
        lower = (s.x > left + 3) & (s.x < right - 3) & (offset > 7)
        if (lower & upright).any() or s.length[lower].sum() > 0.8 * w:
            continue
        a, b = _sides(s, x, y, slope, left, right)
        if a == left and b == right:
            continue
        top = y + slope * (np.array([left, right]) - x)
        if top.max() >= h - 5 or top.min() < 0.3 * h:
            continue
        poly = np.array([[left, top[0]], [right, top[1]], [b, h], [a, h]], float)
        yield float((right - left) / w + height / h), poly


def _corner(s):
    """Two descending edges and a third edge rising from the same point."""
    h, w = s.h, s.w
    upright = s.upright()
    if upright.sum() < 2:
        return
    edges = (
        (s.dx > 0.08 * w)
        & (abs(s.slope) > 0.12)
        & (abs(s.slope) < 1.8)
        & (s.y > 0.40 * h)
        & (s.y < 0.93 * h)
    )
    for i in np.flatnonzero(edges & (s.slope < 0)):
        right = (
            edges
            & (s.slope > 0)
            & (abs(s.left - s.right[i]) <= 22)
            & (abs(s.top - s.top[i]) <= 14)
        )
        for j in np.flatnonzero(right & (s.dx + s.dx[i] >= 0.30 * w)):
            a, b = s.slope[i], s.slope[j]
            x = (s.top[i] - s.top[j] + s.left[j] * b - s.right[i] * a) / (b - a)
            y = s.top[i] + a * (x - s.right[i])
            if (
                not 0.18 * w < x < 0.82 * w
                or not 0.50 * h < y < 0.80 * h
                or max(abs(s.right[i] - x), abs(s.left[j] - x)) > 16
            ):
                continue
            meets = upright & (abs(s.foot - x) < 10) & (abs(s.bottom - y) < 12)
            if not meets.any() or s.dy[meets].max() <= 0.18 * h:
                continue
            feet = s.bottom - y - (s.foot - x) * np.where(s.foot < x, a, b)
            if s.dy[upright & (abs(feet) < 9)].sum() <= 0.30 * h:
                continue
            # A room has other tall boundaries across the upper field.
            above = s.upright(0.19, 0.16) & (s.bottom < y + 0.10 * h)
            if (
                s.dy[above].sum() <= 1.25 * h
                or s.dy[above].max() <= 0.32 * h
                or np.ptp(s.x[above]) <= 0.53 * w
            ):
                continue
            lintels = (abs(s.slope) < 0.23) & (s.dx > 10) & (s.y < y - 0.18 * h)
            if s.dx[lintels].sum() <= 0.65 * w:
                continue
            # A second shelf or strong uprights below the corner suggest
            # a tabletop or the middle of a cabinet rather than its base.
            offset = s.y - y - (s.x - x) * np.where(s.x < x, a, b)
            if (
                s.length[offset > 8].sum() >= 0.65 * w
                or ((offset > 6) & (s.dx > 12) & (abs(s.slope) < 0.15)).any()
            ):
                continue
            center = (
                (abs(s.x - x) < 0.22 * w) & (s.dy > 0.07 * h) & (abs(s.slope) > 1.8)
            )
            if s.dy[center & (offset > 6)].sum() >= 0.18 * h:
                continue
            left, right = s.left[i], s.right[j]
            low = y + a * (left - x)
            high = y + b * (right - x)
            if max(low, high) >= h - 1:
                continue
            poly = np.array(
                [[left, low], [x, y], [right, high], [right, h], [left, h]], float
            )
            yield float((right - left) / w + s.dy[above].sum() / h), poly


def _lines(gray):
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return None
    m = lines.reshape(-1, 4)
    return m[np.hypot(m[:, 0] - m[:, 2], m[:, 1] - m[:, 3]) >= 7]


def propose(gray):
    """Yield the best-supported floor patch in pixel coordinates."""
    lines = _lines(gray)
    if lines is None or len(lines) < 5:
        return
    s = _Segments(lines, gray.shape)
    options = [*_back(s), *_corner(s)]
    if options:
        score, q = max(options, key=lambda row: row[0])
        yield score, [("floor", q)]
