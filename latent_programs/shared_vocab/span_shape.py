"""Identify broad textile surfaces from edge motifs and their local extent."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import edge_words, terrain_shape
from . import plane_shape as ps
from .profile_shape import HERE


def surface(gray, z, score, words):
    """Fit the exposed spread, joining separated textile evidence at a shared height."""
    n = z.shape[0]
    h, _w = gray.shape
    strength = float(np.mean(np.sort(z.ravel())[-n * 3 // 2 :]))
    value = strength + 0.55 * score + 0.29 * words
    ridges = (z > 0.02).astype("u1")
    # A split across the middle is only a candidate when both sides extend
    # nearly to the base. Require measured support on the far side of the gap.
    covered = ridges[-6:].sum(0) >= 4
    bridge = bool(covered[:4].any() and covered[-4:].any() and strength > 1.16)
    high = words > 4.5 and score > -0.65 and z.max() > 0.4
    if not (value > 2.48 and words > 3.15 or bridge or high):
        return
    v = z.copy()
    if bridge:
        for j in range(n):
            ids = np.flatnonzero(v[j] > 0)
            if len(ids) >= 4 and np.ptp(ids) >= 7:
                v[j, ids[0] : ids[-1]] = np.maximum(0.22, v[j, ids[0] : ids[-1]])
    if high and strength < 0.65:
        # A broad foreground surface may have almost no texture across its top.
        # Continue it only below a sustained horizontal edge with local support.
        dx = np.abs(cv.Sobel(gray, cv.CV_32F, 0, 1) / 8)
        power = np.sqrt(cv.blur(dx * dx, (3, 3)))
        energy = np.minimum(power, 8).mean(1)
        eligible = np.flatnonzero(np.max(z, 1) > 0)
        if len(eligible):
            y = eligible[0]
            ys = np.arange(h)
            band = (
                (abs(ys - (y + 0.5) * h / n) < 0.14 * h)
                & (ys > 0.32 * h)
                & (ys < 0.8 * h)
            )
            if band.any():
                start = ys[band][energy[band].argmax()]
                if energy[start] > 1.05:
                    v[round(start * n / h) :] = np.maximum(
                        v[round(start * n / h) :], 0.22
                    )
    for poly, mass, area in ps.components(gray, v):
        span, depth = np.ptp(poly, axis=0)
        if span < 0.44 or depth < 0.225 or area < 0.146:
            continue
        if poly[:, 1].max() < 0.68 or poly[:, 1].mean() < 0.4:
            continue
        if area < 0.45 * span * depth:
            continue
        # Recover a broad connected outline through local interruptions.
        hull = cv.convexHull(poly.astype("f"))[:, 0]
        if len(hull) < 3:
            continue
        data = {
            "setting": round(score, 4),
            "motifs": round(words, 4),
            "local": round(strength, 4),
            "bridge": bridge,
        }
        # Weak scene evidence needs corroboration from the assembled room.
        data["needs_frame"] = bool(
            bridge and not high and (value <= 2.48 or words <= 3.15)
        )
        return "bed", hull.astype(float), data


@lru_cache(1)
def parameters():
    data = json.loads((HERE / "span_votes.json").read_bytes())
    centers = np.asarray(data["centers"], "f") / 10000
    w = data["linear"]
    linear = np.asarray(w["weights"]) / 1e5, w["bias"]
    return terrain_shape.unpack(data["room"]), centers, linear, data["local"]


def detect(gray):
    if min(gray.shape) < 32 or np.ptp(gray) < 25:
        return []
    setting, centers, linear, model = parameters()
    vote = float(terrain_shape.evaluate(ps.room(gray), setting))
    if vote < -1.3:
        return []
    z = ps.scores(gray, {"b": model})["b"]
    if z.max() <= 0:
        return []
    words = edge_words.judge(gray, centers, linear)
    result = surface(gray, z, vote, words)
    return [result] if result is not None else []


RULE = "broad textile surface with repeating edge motifs and supported width"


def insert(rows, size, found, *, trace=False):
    """Keep the surface in front of room boundaries and behind its occupants."""
    from .object_shapes import reindex

    if not found or len(rows) >= 96:
        return rows
    roles = {p.get("role") for p, _, _ in rows}
    if roles & {
        "bed",
        "sky",
        "water",
        "road",
        "ground",
        "dining_table",
        "chair_slat",
        "oven",
        "sink",
        "toilet",
        "refrigerator",
        "train",
        "bus",
        "car",
    }:
        return rows
    role, q, data = found[0]
    if data["needs_frame"] and not {"window", "wall"} <= roles:
        return rows
    back = {
        "floor",
        "wall",
        "window",
        "window_pane",
        "ceiling",
        "horizontal_slats",
        "curtain",
    }
    start = next(
        (i for i, (p, _, _) in enumerate(rows) if p.get("role") not in back), len(rows)
    )
    info = {
        "rule": RULE,
        "inferred_role": role,
        "method": "RGB rules",
        "uncertain": True,
        **data,
    }
    entry = ({"form": "fabric", "role": role}, q * size, info if trace else RULE)
    return reindex([*rows, entry], [*range(start), len(rows), *range(start, len(rows))])
