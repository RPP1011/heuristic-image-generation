"""Lateral birds with a raised crown, tapered tail, bill and optional stilt legs.

The full silhouette is the root. The head is a clipped crown, the bill a
thin ray extending from it, and legs follow independent streaks below the
belly. The contour can capture the dark back but miss a pale underside.
"""

import cv2 as cv
import numpy as np


def _contours(gray):
    height, width = gray.shape
    smooth = cv.GaussianBlur(gray, (3, 3), 0.62)
    for level in (*range(20, 250, 15), -55, -95):
        if level > 0:
            mask = (smooth < level).astype("u1")
        else:
            edges = cv.Canny(smooth, -level * 0.45, -level)
            mask = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), "u1"))
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(c)
            if (
                w < max(28, 0.23 * width)
                or h < 19
                or not 0.87 * h <= w <= 3.1 * h
                or min(x, y, width - x - w, height - y - h) < 1
            ):
                continue
            area = cv.contourArea(c)
            if not 0.275 * w * h < area < 0.66 * w * h:
                continue
            hull = cv.convexHull(c)
            if not 0.48 * cv.contourArea(hull) < area < 0.94 * cv.contourArea(
                hull
            ) or cv.arcLength(c, True) > 1.6 * cv.arcLength(hull, True):
                continue
            yield c, (x, y, w, h)


def _profile(c, box):
    """Check the near crown, intervening flank and opposite tail on a common grid."""
    x, y, w, h = box
    mask = np.zeros((h, w), "u1")
    cv.drawContours(mask, [c], -1, 255, -1, offset=(-x, -y))
    q = cv.resize(mask, (32, 24), interpolation=cv.INTER_AREA)
    left, right = cv.sumElems(q[:4, :11])[0], cv.sumElems(q[:4, -11:])[0]
    if min(left, right) > 2000:
        return
    flip = left < right
    if flip:
        q = q[:, ::-1]
    if (
        cv.sumElems(q[:6, :11])[0] < 3150
        or cv.sumElems(q[:4, 14:])[0] > 2300
        or cv.sumElems(q[7:15, 8:17])[0] < 6000
        or cv.sumElems(q[:21, 21:26])[0] < 2850
        or cv.sumElems(q[:, -2:])[0] > 3400
    ):
        return
    q = q > 110
    front = np.flatnonzero(q[:, 0])
    tail = np.flatnonzero(q[:, -2:].any(1))
    if not len(front) or not len(tail) or front.max() > 17 or np.ptp(tail) > 9:
        return
    if (
        not q[:, 3:29].any(0).all()
        or q[0:5, 2:10].mean() <= 0.2
        or q[6:22, 9:20].mean() <= 0.55
    ):
        return
    top = q.argmax(0)
    bottom = 24 - q[::-1].argmax(0)
    thick = q.sum(0)
    crown = np.flatnonzero(top[:13] <= top[:13].min() + 1)
    rise = top[12:19].mean() - top[crown].mean()
    back = abs(np.diff(top[9:], n=2)).mean()
    if (
        not 2.3 <= crown.mean() <= 9
        or not 2.9 < rise < 14
        or back > 1.4
        or (bottom[-1] + top[-1]) * 0.5 < 8
        or thick[28:].mean() > 6
        or thick[0] > 9
        or thick[18:25].mean() > 14
    ):
        return
    upright = (
        rise > 8
        and back < 1
        and abs(np.diff(bottom[10:], n=2)).mean() < 1
        and thick[0] <= 5
        and thick[28:].mean() < 4.5
    )
    return flip, round(crown.mean() * 2), upright


def _beak(image, center, aspect):
    """Seek a dark shaft bounded on both sides as it leaves the head."""
    slope = np.arange(-0.65, 1.36, 0.1, dtype="f")[:, None, None]
    origin = np.arange(2, 16, dtype="f")[None, :, None]
    d = np.arange(2, 23, dtype="f")[None, None, :]
    v = 8 + origin + slope * d * aspect
    u = (center + 14 - d) + v * 0

    def sample(shift):
        return cv.remap(
            image,
            u.reshape(-1, 21),
            v.reshape(-1, 21) + shift,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).reshape(v.shape)

    mid = sample(0)
    delta = 2.75 * aspect
    contrast = np.minimum(sample(-delta), sample(delta)) - mid
    spans = np.lib.stride_tricks.sliding_window_view(
        np.clip(contrast, -80, 80), 8, axis=2
    )
    votes = spans[:, :, 3:9].mean(-1)
    j, k, start = np.unravel_index(votes.argmax(), votes.shape)
    end = int(start) + 12
    while end < 22 and contrast[j, k, end - 1] > 15:
        end += 1
    return float(votes[j, k, start]), k + 2, float(slope[j, 0, 0]), end


def _legs(gray, x, y, w, h):
    """Trace up to two independent slanting legs with contrast on both sides."""
    col = np.arange(18, 49, dtype="f")[:, None, None]
    d = np.arange(24, dtype="f")[None, None, :]
    slope = np.arange(-0.5, 0.55, 0.1, dtype="f")[None, :, None]
    u = x - 0.5 + col * w / 64 + slope * d * w / 64
    v = y + h * 0.85 + d * w / 64 + u * 0

    def sample(dx):
        return (
            cv.remap(
                gray,
                (u + dx).reshape(-1, 24),
                v.reshape(-1, 24),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            .reshape(u.shape)
            .astype("f")
        )

    delta = max(2, w * 0.038)
    trace = np.minimum(sample(-delta), sample(delta)) - sample(0)
    scores = np.clip(trace, -25, 80)[:, :, :18].mean(2)
    found = []
    for _ in range(2):
        j, k = np.unravel_index(scores.argmax(), scores.shape)
        support = np.flatnonzero(trace[j, k] > 18)
        if len(support) < 6:
            break
        end = min(23, support[-1])
        line = np.array([[u[j, k, 0], v[j, k, 0]], [u[j, k, end], v[j, k, end]]]) + 0.5
        found.append((float(scores[j, k]), line))
        scores[max(0, j - 5) : j + 6] = -100
    return found


def _shorten(c):
    tolerance = 0.4
    while True:
        poly = cv.approxPolyDP(c, tolerance, True)
        if len(poly) <= 12:
            return poly.reshape(-1, 2).astype(float) + 0.5
        tolerance *= 1.18


def _underside(g, poly):
    # Find a second, contrasting bounded region that follows the underside.
    # Sample the terminal point of each occupied column and scan downwards.
    m = cv.fillPoly(np.zeros_like(g), [np.rint(poly - 0.5).astype("i4")], 1)
    x, _, w, _ = cv.boundingRect(m)
    grid = np.arange(x + round(w * 0.12), x + round(w * 0.87))
    bottom = len(m) - 1 - np.argmax(m[::-1, grid], axis=0)
    limit = round(w * 0.26)
    y0 = np.arange(-3, limit + 1)[:, None] + bottom
    if y0.min() < 0 or y0.max() >= len(g):
        return
    vals = g[y0, grid].astype("f")
    diff = vals[5:] - vals[:3].mean(0)
    band = abs(diff) > 65
    # minimum-width bright or dark ridge gives the starting edge
    outer = vals[-3:].mean(0)
    size = vals.shape[0]
    is_peak = (abs(vals[5:] - outer) > 42) & ((vals[5:] - outer) * diff > 0) & band
    score = is_peak.sum(0)
    supports = np.flatnonzero((score >= 0.052 * w) & is_peak[:3].any(0))
    if len(supports) < 0.40 * w:
        return
    floor = size - 4 - is_peak[::-1].argmax(0)
    bound = np.column_stack([grid[supports], bottom[supports] + floor[supports]])
    if np.abs(np.diff(bound[:, 1])).mean() > 2:
        return
    outline = np.concatenate(
        [bound, np.column_stack([grid[supports], bottom[supports]])[::-1]]
    )
    joined = cv.fillPoly(m, [outline.astype("i4")], 1)
    # Close short gaps between the new underside and the measured breast.
    k = 2 * round(0.07 * w) + 1
    joined = cv.morphologyEx(
        joined, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    )
    c = max(
        cv.findContours(joined, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
    )
    return _shorten(c)


def _shaft(line, width):
    a, b = line
    delta = b - a
    dx, dy = delta / max(np.linalg.norm(delta), 1)
    d = np.array([dy, -dx]) * width
    return np.array([a + d, b + 0.55 * d, b - 0.55 * d, a - d])


def _fit(g, c, box):
    profile = _profile(c, box)
    if profile is None:
        return
    flip, center, upright = profile
    x, y, w, h = box
    canvas = np.zeros_like(g)
    cv.drawContours(canvas, [c], -1, 255, -1)
    if flip:
        g = cv.flip(g, 1)
        canvas = cv.flip(canvas, 1)
        x = g.shape[1] - x - w
    row, col = np.mgrid[-8:57, -14:72].astype("f")
    u = x - 0.5 + (col + 0.5) * w / 64
    v = y - 0.5 + (row + 0.5) * h / 48
    q = cv.remap(canvas, u, v, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)
    image = cv.remap(g, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(
        "f"
    )
    outer = cv.dilate(q, np.ones((5, 5), "u1"))
    around = cv.dilate(q, np.ones((13, 13), "u1")) - outer
    head = image[2:24, 2:36][outer[2:24, 2:36] == 0]
    if (
        not head.size
        or head.std() > 28
        or abs(np.diff(image, axis=1)[around[:, 1:] > 0]).mean() > 6
    ):
        return
    bill, level, tilt, length = _beak(image, center, 0.75 * w / h)
    if bill < 16:
        return
    legs = _legs(g, x, y, w, h)
    first, second = ([v for v, _ in legs] + [0, 0])[:2]
    standing = first > 20 and first + bill > 72 and (second > 13 or bill > 42)
    long_bill = (
        length - center > 8
        and tilt > 0.35
        and level <= 10
        and head.std() < 15
        and bill > 18
    )
    core = image[cv.erode(q, np.ones((5, 5), "u1")) > 0]
    high_neck = (
        upright
        and level <= 13
        and bill > 38
        and core.size > 100
        and abs(core.mean() - image[around > 0].mean()) > 65
    )
    if not (standing or high_neck or long_bill):
        return

    def put(path):
        if flip:
            path[:, 0] = g.shape[1] - path[:, 0]
        return np.clip(path, 0, g.shape[::-1])

    parts = [("bird", _shorten(c))]
    # Clip the head to measured crown pixels. Retain the root when a local
    # contour is too small to split off a reliable child.
    crowny = y + min(h * 0.22, w * 0.12)
    crownx = x + (center + 0.5) * w / 64
    radius = max(3, min(0.145 * w, 0.31 * h))
    yy, xx = np.indices(g.shape)
    cap = canvas * ((xx + 0.5 - crownx) ** 2 + (yy + 0.5 - crowny) ** 2 < radius**2)
    head_c = max(
        cv.findContours(cap, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
        default=None,
    )
    if head_c is not None and cv.contourArea(head_c) > 7:
        parts.append(("bird_head", put(_shorten(head_c))))
        t = np.array([0.5 * radius, length * w / 64])
        path = np.column_stack([crownx - t, y + (level + 0.5) * h / 48 + t * tilt])
        parts.append(("bird_beak", put(_shaft(path, max(0.75, w * 0.019))), 1))
    if standing:
        for strength, line in legs:
            if strength > 20:
                parts.append(("bird_leg", put(_shaft(line, max(0.7, w * 0.015)))))
    return float((bill + first + 0.5 * second) / 160), parts


def propose(gray):
    """Keep only the strongest overlapping measurement of an individual."""
    choices = []
    for c, box in _contours(gray):
        result = _fit(gray, c, box)
        if result is not None:
            choices.append((*result, box))
    seen = []
    for score, parts, (x, y, w, h) in sorted(choices, key=lambda v: -v[0]):
        center = np.array([x + w * 0.5, y + h * 0.5])
        if any(
            np.linalg.norm(center - other) < 0.4 * max(w, width)
            for other, width in seen
        ):
            continue
        seen.append((center, w))
        belly = _underside(gray, parts[0][1])
        if belly is not None:
            parts[0] = ("bird", belly)
        yield score, parts
