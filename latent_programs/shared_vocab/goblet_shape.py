"""Stemmed glasses from left/right edge pairs and local width measurements.

The scan uses a ten-cell window across a 14-row patch, with an object
height of ten cells. Scores are uncalibrated evidence for the shape.
"""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from .near_shape import evaluate
from .profile_shape import HERE

RULE = "opposed vessel walls tapering toward a stem"
WIDTH = 10
ASPECT = 0.48
HEIGHTS = (14, 17, 21, 26, 32, 39, 48, 59, 72, 88, 108, 132)
UNIT = 10
PAD = 2
HEIGHT = UNIT + 2 * PAD


def channels(im):
    # Axis strength with orientation variants, no absolute hue or brightness.
    gx = cv.Sobel(im, cv.CV_32F, 1, 0, ksize=1)
    gy = cv.Sobel(im, cv.CV_32F, 0, 1, ksize=1)
    mag = cv.magnitude(gx, gy)
    scale = 1 / np.sqrt(mag + 4)
    dx = gx * scale
    dy = gy * scale
    ux = np.abs(dx)
    uy = np.abs(dy)
    layers = cv.merge(
        (ux, uy, np.abs(dx + dy) * 0.707, np.abs(dx - dy) * 0.707, dx, dy)
    )
    cells = cv.GaussianBlur(layers, (5, 5), 0.92)[::2, ::2]
    energy = cv.blur(cells[:, :, 0] ** 2 + cells[:, :, 1] ** 2, (5, 5))
    cells *= 1 / np.sqrt(energy[:, :, None] + 1.2)
    return np.clip(cells, -1.55, 1.55)


def levels(g):
    for h in HEIGHTS:
        if h > 1.24 * len(g):
            break
        s = 2 * UNIT / h
        if min(g.shape) * s < 4:
            continue
        scaled = cv.resize(
            g,
            None,
            fx=s,
            fy=s,
            interpolation=cv.INTER_LINEAR if s > 1 else cv.INTER_AREA,
        )
        f = channels(scaled)
        yield h, cv.copyMakeBorder(f, PAD + 1, PAD + 1, 4, 4, cv.BORDER_REPLICATE)


def fields(g):
    layers = list(levels(g))
    if not layers:
        return None
    h = sum(len(q) for _, q in layers)
    w = layers[0][1].shape[1]
    dst = np.zeros((h, w, layers[0][1].shape[2]), "f")
    bounds = []
    y = 0
    for height, q in layers:
        size, width = q.shape[:2]
        dst[y : y + size, :width] = q
        bounds.append((height, y, size, width))
        y += size
    return dst, bounds


def categorical(a):
    x, y, left, right, gx, gy = cv.split(a)
    vertical = x / (x + y + 0.01)
    strength = x + y
    bins = (vertical > 0.36).astype("u1") + (vertical > 0.64)
    dirs = np.where(
        bins == 1,
        2 + (left > right).astype("u1"),
        np.where(bins == 0, gy > 0, 4 + (gx > 0).astype("u1")),
    )
    return np.where(
        strength < 0.40, 0, np.where(strength < 0.88, 1 + bins, 4 + dirs)
    ).astype("u1")


def find(data, rule, limit=16):
    if data is None:
        return np.empty((0, 4), dtype="f")
    a, bounds = data
    q = categorical(a)
    groups = []
    width = WIDTH
    H, W = len(q) - HEIGHT + 1, q.shape[1] - width + 1
    if min(H, W) < 1:
        return np.empty((0, 4), dtype="f")
    f = np.zeros((H, W), "f")
    for j in range(width // 2):
        layer = q[:, j : j + W] * 10 + q[:, width - 1 - j : width - 1 - j + W]
        for v in range(HEIGHT):
            f += cv.LUT(layer[v : v + H], rule[v, j])
    best = np.full_like(f, -1e4)
    for h, y, size, w in bounds:
        if size < HEIGHT or w < width:
            continue
        best[y : y + size - HEIGHT + 1, : w - width + 1] = f[
            y : y + size - HEIGHT + 1, : w - width + 1
        ]
    ry, rx = np.where((best >= cv.dilate(best, np.ones((5, 3), "u1"))) & (best > -1e3))
    starts = np.array([r[1] for r in bounds])
    idx = np.searchsorted(starts, ry, "right") - 1
    dx, dy = (WIDTH - 1) / 2 - 4 + 0.25, (HEIGHT - 1) / 2 - PAD - 1 + 0.25
    seen = []
    for j in np.argsort(-best[ry, rx])[: limit * 4]:
        u, v = int(rx[j]), int(ry[j])
        h, start, _, _ = bounds[idx[j]]
        x = (u + dx) * h / UNIT
        y = (v - start + dy) * h / UNIT
        if any(
            abs(x - X) < ASPECT * max(h, H) * 0.58
            and abs(y - Y) < 0.36 * max(h, H)
            and min(h, H) > 0.58 * max(h, H)
            for X, Y, H in seen
        ):
            continue
        seen.append((x, y, h))
        groups.append((x, y, h, float(best[v, u])))
        if len(seen) >= limit:
            break
    return np.array(groups, dtype="f").reshape(-1, 4)


def sample(g, rows):
    x, y, h = rows[:, :3].T[:, :, None, None]
    w = h * np.float32(ASPECT)
    u = np.arange(-16, 17, dtype="f") / 16
    v = np.arange(-20, 21, dtype="f") / 32
    mx = np.broadcast_to(x + u * w - 0.5, (len(rows), 41, 33))
    my = np.broadcast_to(y + v[:, None] * h - 0.5, (len(rows), 41, 33))
    return (
        cv.remap(
            g,
            mx.reshape(-1, 33).astype("f"),
            my.reshape(-1, 33).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .astype("f")
        .reshape(-1, 41, 33)
    )


def describe(g, rows):
    z = sample(g, rows)
    X = z[:, 1:-1, 3:] - z[:, 1:-1, :-3]
    Y = z[:, 3:, 1:-1] - z[:, :-3, 1:-1]
    left = X[:, :, :15][:, :, ::-1]
    right = -X[:, :, 15:]
    center = z[:, 1:-1, 14:19].mean(2)
    a = z[:, 1:-1, 0:4].mean(2)
    b = z[:, 1:-1, -4:].mean(2)

    def two(l, r):
        return np.maximum(
            0,
            np.maximum(
                np.minimum(l.max(2), r.max(2)), np.minimum(-l.min(2), -r.min(2))
            ),
        )

    dx = abs(X)
    side = dx.mean(2)
    core = dx[:, :, 12:18].mean(2)
    outer = 0.5 * (dx[:, :, :4].mean(2) + dx[:, :, -4:].mean(2))
    inside = z[:, 1:-1, 10:23]
    shift = abs(center - (a + b) * 0.5)
    heights = abs(z[:, 2:, 11:22] - z[:, :-2, 11:22]).mean(2)
    opposite = abs(z[:, 1:-1, 6:16] - z[:, 1:-1, 17:27][:, :, ::-1]).mean(2)
    bands = [
        side,
        core,
        outer,
        heights,
        abs(a - b),
        shift,
        shift / (abs(a - b) + 10),
        opposite,
        opposite / (side + 5),
        inside.std(2),
        heights / (side + 4),
    ]
    for i, j in ((0, 5), (5, 11), (10, 15)):
        l = left[:, :, i:j]
        r = right[:, :, i:j]
        pair = two(l, r)
        strength = (abs(l) + abs(r)).mean(2) * 0.5
        weak = np.minimum(abs(l).mean(2), abs(r).mean(2))
        bands.extend(
            [
                strength,
                weak,
                pair,
                pair / (side + 6),
                pair / (outer + 4),
                strength / (core + 4),
                strength / (outer + 4),
                strength / (heights + 4),
            ]
        )
    fields = np.stack(bands, axis=2)
    features = []
    # Above lip, mouth, middle, lower wall, below foot
    for i, j in [(0, 4), (4, 12), (12, 20), (20, 32), (32, 36), (36, 39), (4, 35)]:
        band = fields[:, i:j]
        features.append(band.mean(1))
    for a, b in ((1, 2), (1, 3), (1, 0), (3, 5), (3, 2)):
        features.append((features[a] - features[b]) / (features[a] + features[b] + 1))
    for Y0 in (Y, Y[:, ::-1]):
        for s, t in ((12, 19), (7, 24)):
            band = Y0[:, :, s:t]
            edge = abs(band.mean(2))
            strength = abs(band).mean(2)
            peak = edge[:, 1:8].max(1)
            features.append(
                np.column_stack(
                    (
                        peak,
                        peak / (edge[:, 8:15].mean(1) + 6),
                        peak / (strength[:, 1:8].max(1) + 5),
                        edge[:, 1:8].mean(1),
                        strength[:, 1:8].mean(1),
                    )
                )
            )
    return np.column_stack(features)


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "goblet_votes.json").read_bytes())
    pairs = np.array(data.pop("pairs"), dtype="f") / 100
    return np.pad(pairs, ((0, 0), (0, 0), (0, 156))), data


def shape(row, size):
    """One level, tapered silhouette. The bowl is a linked geometric estimate."""
    x, y, h, _ = row
    side = np.array(
        [
            [0.39, 0],
            [0.5, 0.25],
            [0.37, 0.50],
            [0.060, 0.64],
            [0.060, 0.900],
            [0.39, 0.99],
        ]
    )

    def project(points):
        outline = np.vstack((points, points[::-1] * [-1, 1]))
        q = outline * [ASPECT * h, h] + [x, y - h * 0.5]
        return np.clip(q / size, 0, 1)

    return [("wine_glass", project(side)), ("glass_bowl", project(side[:4]))]


def detect(gray):
    weights, model = parameters()
    rows = find(fields(gray), weights)
    if not len(rows):
        return []
    scores = evaluate(describe(gray, rows), model)
    return [
        (
            score,
            shape(row, gray.shape[::-1]),
            RULE,
            {"pair_score": round(float(row[-1]), 3), "bowl_extent": "estimated"},
        )
        for row, score in zip(rows, scores, strict=True)
        if score >= 1.2
    ]
