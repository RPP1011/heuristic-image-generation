"""Identify small rear-facing cars via paired taillights and their shared body."""

import cv2 as cv
import numpy as np

from . import motorcar_shape as motor
from .lineup_shape import outline

RULE = "opposed rear lights, central mark, cabin edge and grounded axle"


def _lamps(red):
    """Two separate, horizontally aligned returns of similar projected area."""
    h, w = red.shape
    for cut in (40, 95):
        mask = cv.threshold(red, cut, 255, cv.THRESH_BINARY)[1]
        _, _, stats, centers = cv.connectedComponentsWithStats(mask)
        _, _, a, b, s = stats.T
        valid = (
            (s > 2)
            & (s < 0.038 * h * w)
            & (b < 2.5 * a)
            & (a < 5 * b)
            & (s > 0.32 * a * b)
        )
        valid[0] = False
        if not 2 <= valid.sum() <= 160:
            continue
        x, y = centers[valid].T + 0.5
        sizes = s[valid]
        u, v = np.triu_indices(len(x), 1)
        d = np.abs(x[u] - x[v])
        low = np.minimum(sizes[u], sizes[v])
        high = np.maximum(sizes[u], sizes[v])
        ok = (
            (d > 9)
            & (1.44 * d < 0.35 * w)
            & (abs(y[v] - y[u]) < 0.09 * d)
            & (high < 3.8 * low)
            & (high < 0.09 * d * d)
            & (low > 0.0015 * d * d)
        )
        for i, j in zip(u[ok], v[ok]):
            dist = abs(x[i] - x[j])
            yield (x[i] + x[j]) * 0.5, (y[i] + y[j]) * 0.5, dist


def _measure(gray, red, groups):
    """Normalize all distances by lamp separation and require distinct structures."""
    x, y, d = np.array(groups).T
    u, v = np.meshgrid(np.arange(-20, 21) / 20, np.arange(-14, 23) / 20)
    grid = np.stack(
        [p[:, None, None] + d[:, None, None] * q - 0.5 for p, q in [(x, u), (y, v)]],
        axis=-1,
    ).astype("f")

    def patch(z):
        return (
            cv.remap(
                z,
                grid.reshape(-1, 41, 2),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            .reshape(-1, 37, 41)
            .astype("f")
        )

    a, z = patch(gray), patch(red)
    light = z[:, 12:17, [*range(8, 13), *range(28, 33)]].reshape(-1, 5, 2, 5)
    peak = light.max((1, 3)).min(1)
    spread = light.mean((1, 3)).min(1) / (z[:, 5:27, 6:35].mean((1, 2)) + 0.01)
    center = a[:, :, 17:24].mean(2)
    plate = (center[:, 15:23] - np.maximum(center[:, 12:20], center[:, 18:26])).max(1)
    axle = a[:, 20:30, 8:33].mean(2).min(1)
    road = a[:, 30:37, 10:31]
    body = a[:, 12:22, 11:30].mean((1, 2))
    roof = np.ptp(a[:, 5:13, 12:29].mean(2), axis=1)
    return np.column_stack(
        [
            peak,
            spread,
            plate,
            axle,
            body - axle,
            road.mean((1, 2)) - axle,
            road.std((1, 2)),
            roof,
        ]
    )


def _pass(peak, spread, plate, axle, body, road, texture, roof):
    return (
        peak > 50
        and spread > 1.8
        and plate > 20
        and axle < 40
        and body > 20
        and road > max(10, texture * 3)
        and texture < 18
        and roof > 40
    )


def _verify(g, box):
    """Consult the existing cabin and body votes at multiple small displacements."""
    x, y, w, h = box * np.tile(g.shape[::-1], 2)
    delta = np.array(
        [
            [dx, dy, s]
            for dx, dy in [(0, 0), (-0.075, 0), (0.075, 0), (0, -0.07), (0, 0.07)]
            for s in [0.85, 1.0, 1.1]
        ]
    )
    z = delta[:, [0, 1, 2, 2]] * [w, h, w, h] + [x, y, 0, 0]
    return float(np.mean(motor.evaluate(motor.describe(g, z), motor.parameters()[1])))


def detect(gray, image=None):
    """Source RGB proposes lights. Surrounding structure verifies each pair."""
    if image is None or min(image.shape[:2]) < 16:
        return []
    h, w = image.shape[:2]
    r, g, b = cv.split(image)
    red = cv.subtract(r, cv.max(g, b))
    # The road check extends 1.1 lamp spans below the pair. Repeating a
    # clipped bottom row would create artificially low road texture.
    groups = [
        (x, y, d)
        for x, y, d in _lamps(red)
        if 0.46 * d < y and y + 1.1 * d <= h - 0.5 and 0.6 * d < x < w - 0.6 * d
    ]
    if not groups:
        return []
    luminance = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    found = []
    for start in range(0, len(groups), 128):
        batch = groups[start : start + 128]
        for (x, y, d), proof in zip(batch, _measure(luminance, red, batch)):
            if not _pass(*proof):
                continue
            box = np.array([x, y + 0.125 * d, 1.44 * d, 1.17 * d]) / [w, h, w, h]
            evidence = _verify(motor.frame(image), box)
            if evidence < -1.2:
                continue
            poly = np.clip(outline("car", box), 0, 1)
            details = {
                "method": "RGB rules",
                "body_vote": round(evidence, 3),
                "plate_relief": round(float(proof[2]), 2),
                "axle_relief": round(float(proof[5]), 2),
            }
            found.append((2 + evidence, [("car", poly)], RULE, details))
    return found
