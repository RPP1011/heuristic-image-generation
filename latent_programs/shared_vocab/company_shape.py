"""Recheck unused head peaks for an upright body and independent neighbors."""

import numpy as np

from . import census_shape, gait_shape
from .object_shapes import duplicate_person

RULE = "upright body support at an unclaimed head peak"


def separation(peak, other):
    """Symmetric disagreement in head diameters, height in frame and distance."""
    x, y, d = peak[:3]
    a, b, r = other
    return (np.hypot(y - b, 3.2 * (d - r)) + 0.055 * abs(x - a)) / np.sqrt(d * r)


def heads(rows, scale):
    for part, q, _ in rows:
        if part.get("role") != "person_head":
            continue
        q = np.asarray(q) * scale
        x, y = (q.max(0) + q.min(0)) * 0.5
        d = np.ptp(q[:, 0])
        if d > 0:
            yield x, y, d


def candidates(rows, size, shape, peaks):
    # Only the pre-existing scene can support a neighbor. A candidate
    # cannot vote for another candidate in the same pass.
    others = list(heads(rows, np.array(shape[::-1]) / size))
    for peak in peaks:
        x, y, d, value, edge, bottom, width, shift = peak
        if d < 1 or x < 0.3 * d or x > shape[1] - 0.3 * d or y < 0.32 * d:
            continue
        parts = gait_shape.outline(shape, [edge, x, y, d], [bottom, width, shift])
        if duplicate_person(rows, parts[1][1] * size):
            continue
        distances = [separation(peak, h) for h in others]
        closest = min(distances, default=4.0)
        count = sum(v < 2.5 for v in distances)
        bonus = 0.9 * max(0, 1 - closest / 4) + 0.46 * min(count, 2)
        yield peak, parts, value + 0.4 * (edge - 4), bonus


def detect(image, shape, rows, size, peaks):
    """Reuse the fine scan. A stance is measured from RGB for each candidate."""
    result = []
    for peak, parts, base, bonus in candidates(rows, size, shape, peaks):
        x, y, d, _, _, bottom, _, shift = peak
        support = census_shape.stance(image, shape, x, y, d, bottom, shift)
        score = base + 0.36 * support + bonus
        # A second crown can land on the shoulder of an existing person.
        # Require the candidate to own most of its predicted extent.
        if score < 1.7 or support < 0 or covered(rows, size, parts):
            continue
        result.append(
            (
                float(score),
                parts,
                {
                    "peak_score": round(float(base), 5),
                    "neighbor_bonus": round(float(bonus), 5),
                    "stance": round(float(support), 5),
                },
            )
        )
    return sorted(result, key=lambda r: -r[0])


def insert(rows, size, found, *, trace=False):
    return gait_shape.insert(rows, size, found, trace=trace, rule=RULE)


def covered(rows, size, parts):
    q = np.vstack([poly for _, poly in parts]) * size
    lo, hi = q.min(0), q.max(0)
    for j, (part, outline, _) in enumerate(rows):
        if part.get("role") != "person":
            continue
        family = [outline] + [v for a, v, _ in rows if a.get("parent") == j]
        bounds = np.vstack(family)
        extent = np.minimum(hi, bounds.max(0)) - np.maximum(lo, bounds.min(0))
        if np.maximum(extent, 0).prod() >= 0.5 * (hi - lo).prod():
            return True
    return False
