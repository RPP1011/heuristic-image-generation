"""Measure anonymous rectangles and the strips alongside them in a gray scene."""

import cv2 as cv
import numpy as np


def _rectangles(gray):
    """Collect closed regions at several brightness levels and narrow edge gaps."""
    h, w = gray.shape
    soft = cv.GaussianBlur(gray, (3, 3), 0.55)
    edges = cv.Canny(soft, 20, 55)
    masks = [edges, cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((2, 2), "u1"))]
    masks.extend(
        cv.threshold(soft, i, 255, cv.THRESH_BINARY)[1] for i in range(12, 247, 15)
    )
    seen = set()
    for m in masks:
        for contour in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(contour)
            if a < 5 or b < 5 or not 0.18 < a / b < 5.8 or max(a / w, b / h) > 0.94:
                continue
            if cv.contourArea(contour) < 0.58 * a * b:
                continue
            key = (x // 2, y // 2, (x + a) // 2, (y + b) // 2)
            if key in seen:
                continue
            seen.add(key)
            yield x, y, a, b


def _strips(gray, rects):
    """Split or extend horizontal contours along sustained parallel boundaries."""
    seen = set()
    g = gray.astype("f")
    for x, y, w, h in rects:
        if not 1.25 < w / h < 3.5 or h < 7 or w < 13:
            continue
        # Measure the same vertical edges on either side. Broad vertical
        # averages let text or horizontal occluders interrupt the contour.
        t = y + round(0.14 * h)
        b = y + h - round(0.10 * h)
        section = g[t:b]
        if section[:, x : x + w].std() > 55:
            continue
        delta = section[:, 2:] - section[:, :-2]
        support = np.r_[0, abs(delta.clip(-36, 36).mean(0)), 0]
        for edge in (x, x + w):
            for direction in (-1, 1):
                gap = np.arange(max(4, round(0.27 * h)), max(6, round(0.74 * h) + 1))
                ends = edge + direction * gap
                valid = (ends > 0) & (ends < gray.shape[1])
                if not valid.any():
                    continue
                ends = ends[valid]
                j = ends[support[ends].argmax()]
                if support[j] < 10:
                    continue
                l, r = sorted((edge, int(j)))
                token = l // 3, t // 3, r // 3, b // 3
                if token in seen:
                    continue
                seen.add(token)
                yield l, t, r - l, b - t


def _signals(g, rects):
    """Estimate orthogonal support, uniformity, repetition and local continuation."""
    x, y, w, h = np.asarray(rects, dtype="f").T[:, :, None, None]
    u, v = np.meshgrid(
        (np.arange(-13, 37, dtype="f") + 0.5) / 24,
        (np.arange(-6, 22, dtype="f") + 0.5) / 16,
    )
    shape = (len(rects), len(v), len(u.T))
    pts = np.stack([x + u * w - 0.5, y + v * h - 0.5], axis=-1).reshape(-1, len(u.T), 2)
    a = (
        cv.remap(g, pts, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        .reshape(shape)
        .astype("f")
    )
    inside = a[:, 8:20, 15:35]
    vertical = np.diff(inside, axis=1)
    horizontal = np.diff(inside, axis=2)
    cen = inside.mean((1, 2))
    fields = {
        "aspect": (w / h).ravel(),
        "width": w.ravel(),
        "height": h.ravel(),
        "mean": cen,
        "spread": inside.std((1, 2)),
        "row_variation": np.abs(vertical).mean((1, 2)),
        "column_variation": np.abs(horizontal).mean((1, 2)),
        "row_span": np.ptp(inside.mean(2), axis=1),
        "column_span": np.ptp(inside.mean(1), axis=1),
        "crossings_x": (horizontal[:, :, 1:] * horizontal[:, :, :-1] < -9).mean((1, 2)),
        "crossings_y": (vertical[:, 1:] * vertical[:, :-1] < -9).mean((1, 2)),
    }
    for name, band, transition in (
        (
            "left",
            a[:, 8:20, :11],
            a[:, 8:20, 10:13].mean(2) - a[:, 8:20, 14:17].mean(2),
        ),
        (
            "right",
            a[:, 8:20, 39:],
            a[:, 8:20, 37:40].mean(2) - a[:, 8:20, 33:36].mean(2),
        ),
        (
            "upper",
            a[:, :5, 15:35],
            a[:, 3:6, 15:35].mean(1) - a[:, 7:10, 15:35].mean(1),
        ),
        (
            "lower",
            a[:, 23:, 15:35],
            a[:, 22:25, 15:35].mean(1) - a[:, 18:21, 15:35].mean(1),
        ),
    ):
        fields[name + "_step"] = transition.mean(1)
        fields[name + "_edge_fraction"] = (abs(transition) > 12).mean(1)
        fields[name + "_texture"] = abs(np.diff(band, axis=2)).mean((1, 2))
        fields[name + "_difference"] = band.mean((1, 2)) - cen
        fields[name + "_vertical_rib"] = (
            np.minimum(
                band[:, :, 2:] - band[:, :, 1:-1], band[:, :, :-2] - band[:, :, 1:-1]
            )
            .mean(1)
            .max(1)
        )
    return fields


def candidates(gray):
    """Return pixel-space quads and named primitive measurements without decisions."""
    if min(gray.shape) < 6:
        return []
    rects = list(_rectangles(gray))
    rects.extend(list(_strips(gray, rects)))
    result = []
    for k in range(0, len(rects), 96):
        batch = rects[k : k + 96]
        fields = _signals(gray, batch)
        for i, (x, y, w, h) in enumerate(batch):
            poly = np.array(
                [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float
            )
            result.append(
                (poly, {name: float(value[i]) for name, value in fields.items()})
            )
    return result
