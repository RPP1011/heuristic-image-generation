"""Grayscale banana hypotheses on an unpadded 160-pixel frame.

A separate search for an isolated crescent and a repeated fan keeps the
evidence for a bunch distinct from the outline of each individual fruit.
"""

import math

import cv2 as cv
import numpy as np


def _curvature(contour, length, axis, center):
    """Require two curved boundaries and a stable width along their middle."""
    local = (contour[:, 0] - center) @ axis
    # Keep both sides of the outline in each cross section. A triangle has
    # a curved midline too, but one side stays nearly straight.
    bins = np.clip(((local[:, 0] / length + 0.5) * 13).astype(int), 0, 12)
    low = np.full(13, np.inf)
    high = -low
    np.minimum.at(low, bins, local[:, 1])
    np.maximum.at(high, bins, local[:, 1])
    widths = high - low
    if widths.min() <= 0 or not 0.13 < widths.mean() / length < 0.32:
        return 0
    middle = (low + high) / 2
    rise = middle[4:9].mean() - (middle[:2].mean() + middle[-2:].mean()) / 2
    if abs(rise) < 0.075 * length:
        return 0
    variation = widths[2:11].std() / widths.mean()
    taper = widths[[0, -1]].mean() / widths.mean()
    if variation > 0.16 or not 0.38 < taper < 1.3:
        return 0
    if rise > 0:
        low, high = -high, -low
    x = np.linspace(-1, 1, len(low))
    values = np.column_stack([low, high]) / length
    basis = np.column_stack([x * x, x, np.ones_like(x)])
    coef = np.linalg.lstsq(basis, values, rcond=None)[0]
    outer, inner = coef[0]
    if not (0.10 < outer < 0.30 and 0.065 < inner < 0.30):
        return 0
    residual = np.sqrt(np.mean((basis @ coef - values) ** 2, axis=0))
    return float(1 - 4 * residual.sum() - 0.6 * variation - 0.2 * abs(taper - 0.78))


def _boundary(gray, contour):
    """Reject diffuse highlights, broken arcs and rough interiors."""
    q = contour[:, 0].astype(float)
    tangent = np.roll(q, 2, axis=0) - np.roll(q, -2, axis=0)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.maximum(1, np.linalg.norm(normal, axis=1, keepdims=True))
    sites = np.stack([q - 2 * normal, q + 2 * normal]).astype("f")
    outer, inner = cv.remap(gray, sites, None, cv.INTER_LINEAR).astype(float)
    if (inner - outer > 15).mean() < 0.9:
        return False
    mask = cv.drawContours(np.zeros_like(gray), [contour], 0, 1, -1)
    core = cv.erode(mask, None, iterations=2) > 0
    if core.sum() < 20:
        return False
    spread = cv.dilate(gray, None) - cv.erode(gray, None)
    return np.median(spread[core]) < 15


def _arcs(gray):
    """Trace complete curved objects at several luminance levels."""
    h, w = gray.shape
    smooth = cv.GaussianBlur(gray, (3, 3), 0.7)
    for level in range(46, 246, 10):
        mask = (smooth > level).astype("u1")
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            n = len(c)
            if not 68 <= n <= 355:
                continue
            area = -cv.contourArea(c, oriented=True)
            if not 0.014 * n * n < area < 0.079 * n * n:
                continue
            x, y, width, height = cv.boundingRect(c)
            if (
                x <= 0
                or y <= 0
                or x + width >= w
                or y + height >= h
                or max(width, height) < 30
                or math.hypot(width, height) < 0.385 * n
            ):
                continue
            if not 0.40 < area / cv.contourArea(cv.convexHull(c)) < 0.90:
                continue
            center, (a, b), angle = cv.minAreaRect(c)
            length, short = max(a, b), min(a, b)
            if length < max(31, 0.35 * n) or not 0.22 < short / length < 0.63:
                continue
            theta = math.radians(angle if a > b else angle + 90)
            co, si = math.cos(theta), math.sin(theta)
            score = _curvature(c, length, [[co, -si], [si, co]], center)
            if score > 0.72 and _boundary(gray, c):
                yield score, np.asarray(center), length, level, c


def _crescents(gray):
    """Multiple distinct thresholds must support the same outline."""
    arcs = sorted(_arcs(gray), key=lambda a: -a[2])
    seen = set()
    for i, row in enumerate(arcs):
        if i in seen:
            continue
        score, center, length, level, c = row
        group = [i]
        for j in range(i + 1, len(arcs)):
            _, point, span, threshold, _ = arcs[j]
            if (
                j not in seen
                and threshold != level
                and span > 0.7 * length
                and np.linalg.norm(point - center) < 0.16 * length
            ):
                group.append(j)
        if len(group) < 2:
            continue
        # A less regular crescent needs a stronger neighbor at a similar
        # scale. A single stack of nested edges is insufficient.
        if max(arcs[j][0] for j in group) < 0.80 and not any(
            fit >= 0.80
            and 0.65 < span / length < 1.55
            and 0.20 < np.linalg.norm(point - center) / length < 1.15
            for fit, point, span, _, _ in arcs
        ):
            continue
        seen.update(group)
        tolerance = 0.6
        while len(q := cv.approxPolyDP(c, tolerance, True)) > 12:
            tolerance *= 1.25
        if len(q) >= 3:
            yield float(score), q[:, 0] + 0.5


def _lobes(gray):
    """Elongated closed regions above their local surroundings."""
    smooth = cv.GaussianBlur(gray, (3, 3), 0.55)
    for side, level in [(9, 3), (13, 7), (17, 13), (21, 20)]:
        detail = cv.subtract(smooth, cv.blur(smooth, (side, side)))
        mask = (detail > level).astype("u1")
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            n = len(c)
            if not 25 <= n <= 180:
                continue
            area = cv.contourArea(c)
            if not max(30, 0.027 * n * n) < area < 1350:
                continue
            (x, y), (width, length), angle = cv.fitEllipse(c)
            if not (
                max(12, 0.39 * n) < length < min(72, 0.61 * n)
                and max(3, 0.12 * length) < width < 0.43 * length
                and 0.57 < area / (width * length) < 0.90
            ):
                continue
            theta = math.radians(angle + 90)
            fill = area / (width * length)
            yield x, y, width, length, math.cos(theta), math.sin(theta), fill


def _fans(lobes):
    """Find three diverging long axes of similar breadth and distinct tips."""
    lobes = lobes[np.argsort(-lobes[:, 6])]
    centers = lobes[:, :2]
    distance = np.linalg.norm(centers[:, None] - centers, axis=-1)
    alignment = abs(lobes[:, 4:6] @ lobes[:, 4:6].T)
    repeated = (distance < 0.7 * lobes[:, 2]) & (alignment > 0.93)
    use = (lobes[:, 3] >= 14) & (lobes[:, 6] >= 0.64)
    unique = lobes[use & ~np.tril(repeated, -1).any(1)]
    if len(unique) < 3:
        return
    # Test both possible stem ends. Extend each centerline past the visible
    # base to allow for a partly hidden stem.
    tests = np.vstack([unique, unique])
    tests[len(unique) :, 4:6] *= -1
    center = tests[:, :2]
    width, length = tests[:, 2], tests[:, 3]
    axis = tests[:, 4:6]
    root = center - 1.15 * length[:, None] * axis
    tip = center + 0.5 * length[:, None] * axis
    dot = axis @ axis.T
    pairs = (
        (dot < math.cos(math.radians(12)))
        & (dot > math.cos(math.radians(85)))
        & (np.linalg.norm(root[:, None] - root, axis=-1) < 0.75 * length)
        & (np.linalg.norm(tip[:, None] - tip, axis=-1) > width)
        & (np.linalg.norm(center[:, None] - center, axis=-1) > 0.8 * width)
        & (width[:, None] > 0.6 * width)
        & (length[:, None] > 0.65 * length)
    )
    pairs = np.triu(pairs & pairs.T, 1)
    for i in np.flatnonzero(pairs.sum(1) >= 2):
        for j in np.flatnonzero(pairs[i]):
            for k in np.flatnonzero(pairs[i] & pairs[j]):
                ids = [i, j, k]
                angles = np.sort(np.arctan2(axis[ids, 1], axis[ids, 0]))
                gaps = np.sort(np.diff(angles, append=angles[0] + 2 * np.pi))
                if gaps[1] < 2 * gaps[0] and gaps[1] < np.pi / 4:
                    yield tests[ids], root[ids].mean(0)


def _profile(gray, row):
    x, y, width, length, co, si, _ = row
    along = np.linspace(-0.36, 0.36, 15)
    across = np.linspace(-0.65, 0.65, 9)[:, None]
    sites = (
        [x, y]
        + length * along[:, None] * np.array([co, si])
        + width * across[:, :, None] * np.array([si, -co])
    )
    cut = cv.remap(gray, sites.astype("f"), None, cv.INTER_LINEAR).astype(float)
    ridge = cut[3:6]
    return ridge.mean(), ridge.std(), ridge.mean() - cut[[0, -1]].mean(1)


def _extent(gray, row):
    """A bright background on one side biases the ridge toward the dark side."""
    x, y, width, length, co, si, _ = row
    center = np.array([x, y])
    axis, normal = np.array([co, si]), np.array([si, -co])
    tone, _, drop = _profile(gray, row)
    if drop.min() >= 0:
        return center, width + 1.5, length + 1

    def end(sites, direction, limit):
        offsets = np.arange(1, round(limit) + 1)[:, None, None]
        q = sites + offsets * direction
        values = cv.remap(gray, q.astype("f"), None, cv.INTER_LINEAR).astype(float)
        breaks = (abs(values - tone) > 32).mean(1) > 0.5
        return np.argmax(breaks) + 0.5 if breaks.any() else 0

    cross = center + np.linspace(-0.25, 0.25, 11)[:, None] * length * axis
    a, b = [end(cross, sign * normal, 1.65 * width) for sign in (-1, 1)]
    if not (a and b and width <= a + b <= 2.25 * width):
        return center, width + 1.5, length + 1
    center += (b - a) * normal / 2
    width = a + b
    along = center + np.linspace(-0.2, 0.2, 7)[:, None] * width * normal
    a, b = [end(along, sign * axis, 0.95 * length) for sign in (-1, 1)]
    if a and b and 0.8 * length < a + b < 1.7 * length:
        return center + (b - a) * axis / 2, width, a + b
    return center, width, length + 1


def _bunches(gray):
    """An accepted fan can support neighboring lobes of similar size and tone."""
    lobes = np.asarray(list(_lobes(gray)))
    if len(lobes) < 3:
        return
    for fan, root in _fans(lobes):
        profiles = [_profile(gray, row) for row in fan]
        tone = np.mean([v[0] for v in profiles])
        if any(abs(v - tone) > 18 or s > 15 or min(d) < 12 for v, s, d in profiles):
            continue
        width, length = fan[:, 2:4].mean(0)
        group = list(fan)
        for row in sorted(lobes, key=lambda q: -q[6]):
            if not (
                0.68 < row[2] / width < 1.4
                and 0.72 < row[3] / length < 1.4
                and np.linalg.norm(row[:2] - root) < 3 * length
            ):
                continue
            if any(np.linalg.norm(row[:2] - r[:2]) < width for r in group):
                continue
            value, noise, drop = _profile(gray, row)
            if abs(value - tone) < 25 and noise < 15 and max(drop) > 20:
                group.append(row)
        theta = np.arange(12)[:, None] * np.pi / 6
        for row in group:
            center, width, length = _extent(gray, row)
            co, si, score = row[4:]
            poly = (
                center
                + 0.5
                + np.cos(theta) * np.array([co, si]) * length / 2
                + np.sin(theta) * np.array([si, -co]) * width / 2
            )
            yield float(score), np.clip(poly, 0, gray.shape[::-1])


def propose(gray):
    """Yield one independently selectable polygon per measured fruit."""
    accepted = []
    for score, q in [*_crescents(gray), *_bunches(gray)]:
        center = q.mean(0)
        if any(cv.pointPolygonTest(p, tuple(center), False) >= 0 for p in accepted):
            continue
        accepted.append(q.astype("f"))
        yield score, [("banana", q)]
