"""Infer open support surfaces by comparing the structure of horizontal bands."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from .sky_cells import HERE


def grid(gray):
    """Ten depth bands. Each cell summarizes orientation and edge persistence."""
    g = gray.astype("f")
    x = cv.Sobel(g, -1, 1, 0) / 8
    y = cv.Sobel(g, -1, 0, 1) / 8
    a, b = abs(x), abs(y)
    m = np.sqrt(x * x + y * y)

    def pool(z):
        return cv.resize(z, (12, 10), interpolation=cv.INTER_AREA)

    def repeated(e, shape):
        return abs(cv.blur(e, shape)) / (3 + cv.blur(abs(e), shape))

    def line(e, shape):
        return cv.morphologyEx(abs(e), cv.MORPH_OPEN, np.ones(shape, "u1"))

    tile = np.stack(
        [
            m,
            m * m,
            abs(g - cv.blur(g, (3, 3))),
            abs(g - cv.blur(g, (11, 11))),
            m > 3,
            m > 15,
            (a > 6) & (a > 2 * b),
            (b > 6) & (b > 2 * a),
            a,
            b,
            repeated(x, (1, 11)),
            repeated(y, (13, 1)),
            line(x, (7, 1)),
            line(y, (1, 7)),
            np.minimum(a, b),
            x * y / (4 + m),
            (x * np.roll(x, 1, 1) < 0) * a,
            (y * np.roll(y, 1, 0) < 0) * b,
            np.minimum(abs(g - np.roll(g, 4, 1)), abs(g - np.roll(g, -4, 1))),
            np.minimum(abs(g - np.roll(g, 4, 0)), abs(g - np.roll(g, -4, 0))),
        ],
        axis=2,
    )
    q = np.concatenate([pool(z) for z in np.split(tile, 5, axis=2)], axis=2)
    u, v = q[:, :, 8], q[:, :, 9]
    q[:, :, 15] *= np.sign(5.5 - np.arange(12))
    return np.concatenate(
        [
            q,
            np.stack(
                [
                    (v + 1) / (1 + u),
                    q[:, :, 0] / (1 + np.sqrt(q[:, :, 1])),
                    q[:, :, 2] / (1 + q[:, :, 3]),
                    q[:, :, 12] / (1 + u),
                    q[:, :, 13] / (1 + v),
                    q[:, :, 11] - q[:, :, 10],
                    q[:, :, 6] - q[:, :, 7],
                    q[:, :, 16] / (1 + u),
                    q[:, :, 17] / (1 + v),
                    q[:, :, 14] / (1 + q[:, :, 0]),
                ],
                axis=-1,
            ),
        ],
        axis=2,
    )


def features(q):
    # Compare broad changes with the quietest patches, allowing for occlusion.
    x = q.reshape(5, 2, 12, -1).mean(1)
    aa = x.mean(1)
    sorted_x = np.sort(x, axis=1)
    bands = np.stack(
        [
            aa,
            sorted_x[:, :4].mean(1),
            sorted_x[:, -3:].mean(1),
            x[:, 3:9].mean(1),
            abs(x[:, 1:] - x[:, :-1]).mean(1),
        ],
        axis=1,
    )
    return np.r_[
        bands.ravel(),
        np.diff(aa, axis=0).ravel(),
        aa[-1] - aa[2],
        aa[-2:].mean(0) - aa[:3].mean(0),
        bands.mean(0).ravel(),
    ]


def levels(q):
    avg = q.mean(1)
    low = np.sort(q, axis=1)[:, :5].mean(1)
    middle = q[:, 3:9].mean(1)
    pre = np.r_[avg[0:1], avg[:-1]]
    above = avg.cumsum(0) / np.arange(1, 11)[:, None]
    below = avg[::-1].cumsum(0)[::-1] / np.arange(10, 0, -1)[:, None]
    return np.column_stack(
        [avg, low, middle, above, below, pre - avg, above - below, np.arange(10)]
    )


def unpack(data):
    scale = data["units"]
    c, s, w = np.asarray(data["linear"], float) / scale
    idx, cut, vote = np.array(data["checks"]).T
    return c, s, w, idx, cut / scale, vote / scale


def evaluate(x, params):
    c, s, w, idx, cut, vote = params
    return np.clip((x - c) / s, -4, 4) @ w + np.where(
        x[..., idx] > cut, vote, -vote
    ).sum(-1)


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "terrain_votes.json").read_bytes())
    return {k: unpack(d) for k, d in data.items()}


def edge(gray, start):
    """Seek the same transition across the view, allowing for sloping ground."""
    h, w = gray.shape
    g = gray.astype("f")
    y = cv.Sobel(g, -1, 0, 1) / 8
    x = cv.Sobel(g, -1, 1, 0) / 8
    # Horizontal contours and the ends of clusters of upright edges.
    u = cv.blur(abs(x), (max(3, w // 7), 7))
    base = cv.blur(abs(y), (max(3, w // 7), 3))
    width = max(2, h // 24)
    step = np.maximum(0, np.roll(u, width, 0) - np.roll(u, -width, 0))
    strength = (base + step) / (4 + cv.blur(base + u, (5, 17)))
    points = np.linspace(0, w, 8)
    idx = np.arange(h)
    raw = strength[:, np.minimum(w - 1, np.rint(points).astype(int))].T
    raw[:, :width] = 0
    raw[:, -width:] = 0
    prior = h * start
    energy = raw.clip(max=2) - ((idx - prior) / (0.11 * h)) ** 2
    penalty = ((idx[:, None] - idx) / (0.054 * h)) ** 2
    trace = []
    for j in range(1, len(points)):
        prev = energy[j - 1, :, None] - penalty
        energy[j] += prev.max(0)
        trace.append(prev.argmax(0))
    path = [energy[-1].argmax()]
    for back in reversed(trace):
        path.append(back[path[-1]])
    return np.vstack([np.column_stack((points, path[::-1])), [w, h], [0, h]])


def detect(gray):
    if min(gray.shape) < 32 or np.ptp(gray) < 25:
        return
    params = parameters()
    first = grid(gray)
    # Stationary noise has similar local edge energy across the entire
    # frame. It cannot establish a transition to an outdoor surface.
    energy = first[:, :, 0]
    if energy.std() < 0.15 * (0.1 + energy.mean()):
        return
    grids = [first, grid(cv.flip(gray, 1))]
    x = np.stack([features(q) for q in grids]).astype("f").astype(float)
    confidence = float(evaluate(x, params["gr"]).mean())
    if confidence < 1.9:
        return
    bands = np.stack([levels(q) for q in grids]).astype("f").astype(float)
    votes = evaluate(bands, params["boundary"]).mean(0)
    if votes[-2:].mean() < 1:
        return
    cost = np.cumsum(votes[::-1] - 0.4)[::-1]
    # Retain uncertainty between two nearby possible horizons.
    prob = np.exp((cost - cost.max()) * 2)
    start = float(prob @ np.arange(10) / prob.sum() / 10)
    road = float(evaluate(x, params["r"]).mean())
    return confidence, road, edge(gray, start) / gray.shape[1::-1]


RULE = "bottom-connected support with a continuous change in edge structure"


def insert(rows, size, found, *, trace=False):
    """Insert behind existing labels. Preserve all sibling and child transforms."""
    if found is None or len(rows) >= 96:
        return rows
    roles = {p.get("role") for p, _, _ in rows}
    if roles.intersection({"floor", "water", "road", "ground"}):
        return rows
    confidence, road, poly = found
    traffic = bool(
        roles.intersection({"car", "bus", "traffic_light", "stop_sign", "motorcycle"})
    )
    specific = road >= 4 or (traffic and road >= 1)
    role, form = ("road", "slab") if specific else ("ground", "clay")
    details = {
        "method": "RGB rules",
        "rule": RULE,
        "inferred_role": role,
        "fit": round(confidence, 5),
        "road_vote": round(road, 5),
        "traffic_support": traffic,
        "uncertain": True,
    }
    return [
        ({"form": form, "role": role}, poly * size, details if trace else RULE),
        *(
            ({**part, "parent": part["parent"] + 1} if "parent" in part else part, q, t)
            for part, q, t in rows
        ),
    ]
