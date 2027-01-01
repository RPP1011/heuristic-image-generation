"""Recognize signal heads by a light in a framed box or protruding visors.

The side view exposes the periodic notches along one edge of the housing.
The rear edge must continue past the notches. A face-on view can instead
show a single active aperture on an otherwise dark plate with a light rim.
No inference about the color of the light follows from either test.
"""

import cv2 as cv
import numpy as np

from . import traffic_shape


def housings(g):
    """Normalize a dark upright component to a 16 by 42 body with margins."""
    for v in (30, 50, 75, 100, 125, 155):
        bw = cv.threshold(g, v, 255, cv.THRESH_BINARY_INV)[1]
        for m in (bw, cv.morphologyEx(bw, cv.MORPH_OPEN, np.ones((3, 3), "u1"))):
            for c in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv.boundingRect(c)
                if (
                    w < 3
                    or h < 8
                    or x < 1
                    or y < 1
                    or x + w >= g.shape[1]
                    or y + h >= len(g)
                    or not 0.19 < w / h < 0.74
                ):
                    continue
                area = cv.contourArea(c)
                if area < 0.46 * (w - 1) * (h - 1):
                    continue
                rect = cv.minAreaRect(c)
                if abs((rect[2] + 45) % 90 - 45) > 16:
                    continue
                q = cv.boxPoints(rect)
                q = np.roll(q, -np.argmin(q[:, 1] + q[:, 0]), axis=0)
                if q[1, 0] < q[-1, 0]:
                    q = q[[0, 3, 2, 1]]
                u = q[1] - q[0]
                d = q[3] - q[0]
                a = np.linalg.norm(u)
                b = np.linalg.norm(d)
                if (
                    min(a, b) < 1
                    or not 0.245 < (a + 1) / (b + 1) < 0.59
                    or area < 0.67 * a * b
                ):
                    continue
                u = u / a
                d = d / b
                e = q[0] - 0.5 * (u + d)
                u *= (a + 1) / 16
                d *= (b + 1) / 42
                M = np.stack((u, d, e - 15.5 * u - 9.5 * d), 1)
                patch = cv.warpAffine(
                    g,
                    M,
                    (48, 62),
                    flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                    borderMode=cv.BORDER_REPLICATE,
                )
                yield M, patch


def _map(m, points):
    # The sampling transform maps integer center coordinates. Shapes use edges.
    return np.asarray(points) @ m[:, :2].T + m[:, 2] + 0.5


def _side(img, m):
    """Require a notch between every neighboring pair, with a solid back."""
    profile = img[10:52, 14:21].mean(1)
    spine = img[10:52, 24:29].mean(1)
    if spine.mean() > 120 or img[11:51, 27:30].mean(1).std() > 27:
        return
    front = img[10:52, 8:12].mean(1)
    back = img[12:50, 32:35].mean() - spine.mean()
    if back < 20 or front.mean() < spine.mean() + 25:
        return
    ends = min(
        profile[0], profile[-1], img[5:10, 16:25].mean(), img[52:57, 16:25].mean()
    )
    # A five-hood head can also fit every other tip of a three-hood
    # template. Test the finer spacing first and keep all supported tips.
    for n in (5, 4, 3):
        step = 42 / n
        tips = np.rint(np.arange(0.5, n) * step).astype(int)
        gaps = np.rint(tips[:-1] + step * 0.5).astype(int)
        lows = np.array([np.argmin(profile[k - 3 : k + 3]) + k - 3 for k in tips])
        highs = np.array([np.argmax(profile[k - 3 : k + 3]) + k - 3 for k in gaps])
        err = max(abs(np.diff(lows) - step))
        tips_dark = profile[lows]
        relief = profile[highs].min() - tips_dark.max()
        clear = ends - tips_dark.max()
        if relief < 15 or clear < 9 or err > 0.3 * step:
            continue
        edge = (img[10 + lows, 11:14].mean(1) - tips_dark).min()
        if edge < 20:
            continue
        gap = img[10 + highs, 18:21].mean(1).min() - img[10 + lows, 19:23].mean(1).max()
        if gap < 5:
            continue
        rear = np.maximum(
            spine[highs] - np.maximum(spine[lows[:-1]], spine[lows[1:]]), 0
        ).max()
        variation = np.ptp(img[10 + lows, 19:27].mean(1))
        score = (
            relief * 0.5
            + 0.25 * min(100, clear)
            + 0.23 * edge
            + 0.10 * back
            - 0.2 * variation
            - 0.6 * rear
            - 0.2 * front.std()
            - 2 * err
            - 0.5 * np.diff(spine).std()
        )
        if score < 23:
            continue
        parts = [
            (
                "traffic_light",
                _map(m, [(21, 9.5), (31.5, 9.5), (31.5, 51.5), (21, 51.5)]),
            )
        ]
        borders = np.r_[0, highs, 42] + 9.5
        for k, j in enumerate(lows):
            a, b = borders[k : k + 2]
            center = np.clip(10 + j, a + 0.22 * (b - a), b - 0.22 * (b - a))
            parts.append(
                (
                    "signal_visor",
                    _map(
                        m,
                        [
                            (24, a),
                            (18, a + 0.04 * step),
                            (15.5, center - 0.18 * step),
                            (15.5, center + 0.18 * step),
                            (18, b - 0.04 * step),
                            (24, b),
                        ],
                    ),
                )
            )
        yield float(score) / 100, parts
        return


def _face(img, m):
    """The lit aperture must be surrounded on all four sides by darker material."""
    active = img[14:20, 21:27].mean()
    blank = img[24:49, 18:30].mean()
    # Reflections from the two inactive apertures should interrupt each
    # part of the dark run. A single isolated dot on a flat box fails.
    if active < blank + 37 or not 4 < img[24:49, 20:28].std() < 18:
        return
    if any(np.ptp(img[y : y + 12, 20:28].mean(1)) < 6 for y in (24, 37)):
        return
    edge = max(
        img[10:13, 19:29].mean(),
        img[21:25, 19:29].mean(),
        img[12:23, 17:19].mean(),
        img[12:23, 29:31].mean(),
    )
    lift = img[13:21, 20:28].mean() - edge
    if lift < 23:
        return
    outer = min(
        img[13:49, 13:16].max(1).mean(),
        img[13:49, 32:35].max(1).mean(),
        img[7:10, 19:29].max(0).mean(),
        img[52:55, 19:29].max(0).mean(),
    )
    if outer < blank + 60:
        return
    # Estimate the aperture from the illuminated area rather than assume the lens size.
    y, x = np.where(img[11:23, 18:30] > 0.5 * (active + edge))
    if len(y) < 8:
        return
    r = np.sqrt(len(y) / np.pi)
    t = np.arange(10) * np.pi / 5
    light = np.stack([x.mean() + 18 + r * np.cos(t), y.mean() + 11 + r * np.sin(t)], 1)
    return float(lift) / 150, [
        ("traffic_light", _map(m, [(15, 9), (32, 9), (32, 52), (15, 52)])),
        ("signal_lens", _map(m, light)),
    ]


def additional(gray):
    for m, img in housings(gray):
        # A reflection can exchange the leading and trailing edges. A light can
        # occur at either end without changing the dimensions of its plate.
        for axis in (0, 1):
            reverse = m.copy()
            reverse[:, 2] += (img.shape[1 - axis] - 1) * m[:, axis]
            reverse[:, axis] *= -1
            if axis == 0:
                yield from _side(img, m)
                yield from _side(img[:, ::-1], reverse)
            else:
                for data, transform in ((img, m), (img[::-1], reverse)):
                    result = _face(data, transform)
                    if result is not None:
                        yield result


def propose(gray):
    """Keep resolved frontal lens stacks before testing complementary shapes."""
    kept = []
    for score, parts in traffic_shape.propose(gray):
        kept.append(parts[0][1].mean(0))
        yield score, parts
    for score, parts in sorted(additional(gray), key=lambda v: -v[0]):
        points = np.vstack([q for _, q in parts])
        center = (points.min(0) + points.max(0)) * 0.5
        if any(np.linalg.norm(center - z) < 0.32 * np.ptp(points[:, 1]) for z in kept):
            continue
        kept.append(center)
        yield score, [(role, np.clip(q, 0, gray.shape[1::-1])) for role, q in parts]


def finer(rgb):
    """Measure smaller housings before reducing a large source to the audit grid."""
    if max(rgb.shape[:2]) < 320 or min(rgb.shape[:2]) < 0.15 * max(rgb.shape[:2]):
        return
    ratio = 320 / max(rgb.shape[:2])
    image = cv.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    for score, parts in sorted(additional(gray), key=lambda r: -r[0]):
        yield score, [(name, np.clip(q / gray.shape[::-1], 0, 1)) for name, q in parts]


def _position(outlines):
    points = np.vstack(outlines)
    return 0.5 * (points.min(0) + points.max(0)), np.ptp(points[:, 1])


def supplement(items, proposals):
    """Keep first-scale positions. One well-supported housing can anchor companions."""
    from .object_shapes import FORMS

    old = []
    for j, (part, poly, _) in enumerate(items.rows):
        if part.get("role") == "traffic_light":
            old.append(
                _position(
                    [poly]
                    + [p for child, p, _ in items.rows if child.get("parent") == j]
                )
            )
    candidates = []
    seen = []
    for score, parts in proposals:
        scaled = [(name, q * items.size) for name, q in parts]
        center, height = _position([q for _, q in scaled])
        if any(np.linalg.norm(center - z) < 0.32 * height for z, _ in seen):
            continue
        seen.append((center, height))
        if any(np.linalg.norm(center - z) < 0.32 * max(height, h) for z, h in old):
            continue
        candidates.append((score, scaled))

    if not old and not any(s >= 0.6 for s, _ in candidates):
        return 0
    n = 0
    for score, parts in candidates:
        if len(items.rows) + len(parts) > 96:
            continue
        root = None
        for j, (name, q) in enumerate(parts):
            idx = items.add(
                name,
                FORMS[name],
                q,
                "fine-scale visor row or lit aperture",
                root,
                fit=round(float(score), 5),
                uncertain=True,
            )
            if j == 0:
                if idx is None:
                    break
                n += 1
                root = idx
    return n
