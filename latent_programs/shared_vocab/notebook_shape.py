"""Identify an open notebook by the geometry of two joined planes.

Trace the display from a brightness contour. Its lower edge provides a local
coordinate frame to search the full photograph for a wider projected deck.
An inset field of key-sized variations has its own evidence requirement.
"""

import cv2 as cv
import numpy as np


def _screens(g, *, broad=False):
    """Convex, nearly rectangular intensity islands of either polarity."""
    h, w = g.shape
    soft = cv.GaussianBlur(g, (3, 3), 0.6)
    layers = [cv.Canny(soft, 20, 55)] + [
        cv.threshold(soft, t, 255, cv.THRESH_BINARY)[1]
        for t in dict.fromkeys((*range(25, 240, 35), *range(15, 240, 15)))
    ]
    if broad:
        # Include fragmented frames and dark casings against bright rooms.
        for low, high in ((15, 35), (40, 95)):
            edges = cv.Canny(soft, low, high)
            layers.append(cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), "u1")))
        layers.extend(
            cv.threshold(g, t, 255, cv.THRESH_BINARY)[1] for t in range(20, 246, 20)
        )
    seen = []
    min_width, min_height = (15, 9) if broad else (22, 12)
    for v in layers:
        for poly in cv.findContours(v, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, dx, dy = cv.boundingRect(poly)
            if (
                dx < min_width
                or dy < min_height
                or dy / dx > 1.4
                or not 0 < x < w - dx
                or not 0 < y < h - dy
                or dx / dy > 4
            ):
                continue
            hull = cv.convexHull(poly)
            area = cv.contourArea(hull)
            if area < 0.5 * dx * dy or abs(cv.contourArea(poly)) < 0.68 * area:
                continue
            q = cv.approxPolyDP(hull, 0.055 * dx, True)
            if len(q) > 4:
                q = cv.approxPolyDP(hull, 0.1 * dx, True)
            if len(q) != 4 or cv.contourArea(q) < 0.78 * area:
                continue
            q = q[:, 0].astype("f")
            i = np.argmin(q.sum(1))
            a, b, c, d = q = np.roll(q, -i, axis=0)
            u, t = b - a, c - d
            left, right = d - a, c - b
            width = (u[0] + t[0]) * 0.5
            if (
                width < min_width - 2
                or abs(t[1]) > 0.48 * width
                or abs(u[1]) > 0.48 * width
            ):
                continue
            if abs(t[0] - u[0]) > 0.35 * width or abs(t[1] - u[1]) > 0.25 * width:
                continue
            if (
                abs(left[0]) > 0.48 * left[1]
                or abs(right[0]) > 0.48 * right[1]
                or not 0.42 * width < (left[1] + right[1]) / 2 < 1.05 * width
            ):
                continue
            if min(left[1], right[1]) < 0.58 * max(left[1], right[1]):
                continue
            if any(abs(q - p).max() < 2 for p in seen):
                continue
            if not broad and h - max(c[1], d[1]) < 0.15 * width:
                continue
            seen.append(q)
            yield q


def _read(g, z):
    return cv.remap(
        g, z.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")


def _deck(g, q):
    """Compare coherent, independently measured left, right and front steps."""
    c, d = q[2:]
    u = c - d
    w = np.linalg.norm(u)
    v = np.asarray([-u[1], u[0]])
    h = (c + d) / 2
    # Sample the foreground in a rectified coordinate frame.
    lines = np.mgrid[0.245:0.805:0.018, -0.13:0.14:0.032].reshape(2, -1)
    x = np.linspace(-0.41, 0.41, 40)[None, :]
    y = lines[0, :, None] + lines[1, :, None] * x
    row = h + x[..., None] * u + y[..., None] * v
    p = (0.018 + 0.36 / w) * v
    z = _read(g, row + p) - _read(g, row - p)
    z = np.clip(z / 26, -1, 1)
    strength = np.abs(z.mean(1))
    peaks = []
    for j in np.argsort(-strength):
        if strength[j] < 0.49 or len(peaks) >= 7:
            break
        r, t = lines[:, j]
        if any(abs(r - s) + 0.45 * abs(t - slope) < 0.036 for s, slope in peaks):
            continue
        peaks.append((r, t))
    if not peaks:
        return
    # Project flanks down from common hinge.
    r, t = np.array(peaks).T[:, :, None]
    x = np.arange(-1.24, 1.251, 0.027)
    y = r + t * x
    pt = h + x[:, None] * u + y[..., None] * v
    good = np.all((pt > 0) & (pt < np.array(g.shape[::-1]) - 1), 2)
    flanks = []
    for sign in [-1, 1]:
        root = h + 0.062 * v + sign * 0.545 * u
        k, j = np.where((x * sign > 0.04) & good)
        if not len(k):
            return
        end = pt[k, j]
        ray = end - root
        z = root + np.linspace(0.16, 0.91, 25)[:, None] * ray[:, None, :]
        norm = ray[:, ::-1] * np.array([1, -1]) / np.linalg.norm(ray, axis=1)[:, None]
        p = (0.018 * w + 0.36) * norm[:, None, :]
        change = _read(g, z + sign * p) - _read(g, z - sign * p)
        consistency = np.clip(change / 24, -1, 1).mean(1)
        values = np.zeros_like(y)
        values[k, j] = consistency
        flanks.append(values)
    i, j, k = np.where(
        (np.abs(flanks[0])[:, :, None] > 0.43)
        & (np.abs(flanks[1])[:, None, :] > 0.43)
        & (x[None, :] - x[:, None] > 1.02)
        & (x[None, :] - x[:, None] < 1.49)
    )
    if not len(i):
        return
    left_support, right_support = flanks[0][i, j], flanks[1][i, k]
    left, right = pt[i, j], pt[i, k]
    shift = (x[j] + x[k]) / 2
    aspect = x[k] - x[j]
    front = np.linspace(-0.47, 0.47, 50)
    pts = (left + right)[:, None, :] * 0.5 + front[:, None] * (right - left)[:, None, :]
    p = (0.018 + 0.36 / w) * v
    edge = _read(g, pts + p) - _read(g, pts - p)
    contrast = np.clip(edge / 24, -1, 1).mean(1)
    score = (
        abs(contrast)
        + abs(left_support)
        + abs(right_support)
        + 0.2 * (left_support * right_support > 0)
        - 0.35 * abs(aspect - 1.25)
        - 0.25 * abs(shift)
    )
    m = np.argmax(score)
    deck = np.array(
        [h + 0.062 * v - 0.545 * u, h + 0.062 * v + 0.545 * u, right[m], left[m]]
    )
    if (
        score[m] < 2.45
        or left_support[m] * right_support[m] < 0
        or aspect[m] < 1.225
        or abs(shift[m]) > 0.4
    ):
        return
    depth = (deck[2] + deck[3] - deck[0] - deck[1]) @ v / (2 * w * w)
    # This view requires a deck that projects toward the observer. A
    # horizontal bar displaced to one side can instead be a loose keyboard.
    if not 0.31 < depth < 0.76 or abs(shift[m]) > 0.75 * depth:
        return
    return float(score[m]), deck, left_support[m] * contrast[m] > 0


def _surface(q, x, y):
    a, b, c, d = q
    return (1 - y) * (a * (1 - x) + b * x) + y * (d * (1 - x) + c * x)


def _sample(g, q):
    return _read(
        g,
        _surface(
            q,
            np.linspace(0.03, 0.97, 47)[:, None],
            np.linspace(0.02, 0.98, 23)[:, None, None],
        ),
    )


def _keys(sample, deck):
    # The upright plane of a cabinet can also have a rectangular window.
    # On a computer the keys occupy the far end of the lower plane. The
    # palms rest in a quieter zone close to its outer edge.
    def variation(x):
        return np.abs(x[:, 2:] + x[:, :-2] - 2 * x[:, 1:-1]).clip(0, 20)

    bed = variation(sample[3:12, 5:-5]).mean()
    rest = variation(sample[14:21, 4:-4]).mean()
    if bed < 5 or bed < 1.5 * rest:
        return
    signal = variation(sample[:, 4:-4])
    rows = signal.mean(1)
    candidates = np.where(rows[1:15] > 0.65 * bed)[0] + 1
    if len(candidates) < 4:
        return
    left, right = np.split(signal[candidates], [signal.shape[1] // 2], axis=1)
    if min(left.mean(), right.mean()) < 0.45 * bed:
        return
    start, end = candidates[0] / 23, (candidates[-1] + 1) / 23
    return _surface(
        deck,
        np.array([[0.08], [0.92], [0.92], [0.08]]),
        np.array([[start], [start], [end], [end]]),
    )


def propose(gray):
    candidates = []
    for q in _screens(gray):
        fit = _deck(gray, q)
        if fit is None:
            continue
        score, deck, consistent = fit
        sample = _sample(gray, deck)
        left, right = sample[14:21, 4:13], sample[14:21, -13:-4]
        noise = 0.5 * (left.std() + right.std())
        if noise > 26:
            continue
        keys = _keys(sample, deck)
        if keys is None:
            # In distant views individual keys merge. Require a strong change
            # across the hinge, similarly smooth palm rests and all three
            # bottom edges to share the same polarity.
            if score < 2.67 or not consistent or noise > 18:
                continue
            display = _sample(gray, q)
            if (
                abs(np.median(display) - np.median(sample)) < 80
                or display.std() < 10
                or sample[4:17, 5:-5].std() > 30
                or abs(np.median(left) - np.median(right)) > 28
            ):
                continue
        a, b, c, d = q
        # The lid extends a little beyond the measured screen. The lower
        # corners of the screen and the common hinge stay distinct.
        lid = np.array(
            [a + 0.05 * (a - b) + 0.08 * (a - d), b + 0.05 * (b - a) + 0.08 * (b - c)]
        )
        body = np.vstack([lid, deck[1], deck[2], deck[3], deck[0]])

        def bounded(z):
            return np.clip(z + 0.5, 0, gray.shape[::-1])

        parts = [("laptop", bounded(body)), ("display", bounded(q))]
        if keys is not None:
            parts.append(("laptop_keyboard", bounded(keys)))
        candidates.append((score, parts))
    centers = []
    for score, parts in sorted(candidates, key=lambda pair: -pair[0]):
        q = parts[1][1]
        center = q.mean(0)
        if any(np.linalg.norm(center - v) < 0.55 * np.ptp(q[:, 0]) for v in centers):
            continue
        centers.append(center)
        yield score, parts
