"""Revisit rejected head peaks at two resolutions with independent stance support."""

import cv2 as cv
import numpy as np

from . import census_shape, company_shape, gait_shape
from .object_shapes import duplicate_person, reindex

RULE = "local crown with scale agreement and an independent stance check"
MINIMUM = -0.95


def compare(rows, size, shape, frame, peaks, extents, votes, windows, reflected):
    """Test all peaks against the same earlier heads. Do not propagate new votes."""
    factor = np.asarray(shape[::-1]) / frame[::-1]
    heads = list(company_shape.heads(rows, np.asarray(shape[::-1]) / size))
    if len(windows):
        weights, centers, tops, heights = np.asarray(windows).T

    def support(x, y, d):
        near = min((company_shape.separation((x, y, d), h) for h in heads), default=10)
        bonus = 0.85 * bool(heads) + 1.25 * max(0, 1 - near / 3.5)
        if not len(windows):
            return bonus, -1, near
        error = np.sqrt(
            ((centers - x) / d) ** 2
            + ((tops + 0.08 * heights - y) / d) ** 2
            + 2.25 * np.log(heights / (d * 7)) ** 2
        )
        return bonus, max(-1, float(np.max(weights - error))), near

    def unused(parts):
        return not (
            duplicate_person(rows, parts[1][1] * size)
            or company_shape.covered(rows, size, parts)
        )

    for peak, extent, vote in zip(peaks, extents, votes, strict=True):
        raw, cx, cy, diameter = peak[:4]
        gait, bottom = extent[:2]
        if vote < -1.8 and gait < -1.5:
            continue
        x, y = factor * [cx, cy]
        d = diameter * factor[1]
        bonus, body, near = support(x, y, d)
        agreement = max(
            [
                max(-0.5, grade - 0.25)
                - np.hypot(x - u, y - v) / d
                - 2 * abs(np.log(d / width))
                for u, v, width, grade, *_ in reflected
            ]
            + [-1.0]
        )
        strength = vote + 0.45 * gait + 0.16 * (bottom - 5) + 0.32 * (raw - 3.5)
        rank = strength + 0.90 * body + 0.45 * agreement + bonus
        if rank < -2.2:
            continue
        parts = gait_shape.outline(frame, peak, extent[1:])
        if unused(parts):
            yield (
                rank,
                parts,
                bottom,
                {
                    "view": "direct",
                    "torso_vote": float(vote),
                    "reflected_support": float(agreement),
                    "body_window": float(body),
                    "neighbor_support": float(bonus),
                    "compatible_head": bool(near < 5),
                },
            )

    for x, y, d, gait, raw, bottom, width, shift in reflected:
        bonus, body, near = support(x, y, d)
        rank = (
            1.3 * gait
            + 0.35 * (raw - 3.65)
            + bonus
            + 0.9 * body
            + 0.18 * (bottom - 5)
            - 0.75
        )
        if rank < -2.2:
            continue
        parts = gait_shape.outline(shape, [raw, x, y, d], [bottom, width, shift])
        if unused(parts):
            yield (
                rank,
                parts,
                bottom,
                {
                    "view": "reflected",
                    "body_window": float(body),
                    "neighbor_support": float(bonus),
                    "compatible_head": bool(near < 5),
                },
            )


def detect(rows, size, shape, image, scan, extents, votes, windows, reflected):
    g, peaks = scan
    if g is None or min(shape) < 24:
        return []
    result = []
    for score, parts, bottom, info in compare(
        rows, size, shape, g.shape, peaks, extents, votes, windows, reflected
    ):
        head = parts[1][1] * shape[::-1]
        x, y = head.mean(0)
        diameter = np.ptp(head[:, 0])
        if diameter < 0.75:
            continue
        body = parts[0][1] * shape[::-1]
        shift = (0.5 * (body[:, 0].min() + body[:, 0].max()) - x) / diameter
        stance = census_shape.stance(image, shape, x, y, diameter, bottom, shift)
        rank = score + 0.65 * stance
        if not info["compatible_head"]:
            rank -= 1.8
        result.append(
            (
                float(rank),
                parts,
                {**info, "stance": float(stance), "before_stance": float(score)},
            )
        )
    return sorted(result, key=lambda t: -t[0])


def insert(rows, size, shape, offers, *, trace=False, minimum=MINIMUM, rule=RULE):
    """Keep the visible heads and bodies behind earlier foreground claims."""
    if not offers:
        return rows
    slot = gait_shape.insertion_index(rows, scenery=True)
    slot = next(
        (
            j
            for j, (a, _, _) in enumerate(rows[:slot])
            if a.get("role") in {"boat", "bed", "tv", "dining_table"}
        ),
        slot,
    )
    scale = np.asarray(shape[::-1]) / size

    def mask(q):
        m = np.zeros(shape, "u1")
        cv.fillPoly(m, [np.rint((q - 0.5) * 16).astype("i4")], 1, shift=4)
        return m

    occupied = np.zeros(shape, "u1")
    for _, q, _ in rows[slot:]:
        occupied |= mask(np.asarray(q) * scale)
    accepted = []
    for vote, parts, info in offers:
        if vote < minimum:
            continue
        if duplicate_person(rows, parts[1][1] * size) or company_shape.covered(
            rows, size, parts
        ):
            continue
        body = mask(parts[0][1] * shape[::-1])
        head = mask(parts[1][1] * shape[::-1])
        # Some silhouettes have separate legs. Keep them attached and
        # include their footprints when checking the next candidate.
        extra = [mask(q * shape[::-1]) for _, q in parts[2:]]
        if (head & (1 - occupied)).sum() < 0.5 * max(1, head.sum()) or (
            body & (1 - occupied)
        ).sum() < 0.5 * max(1, body.sum()):
            continue
        accepted.append((vote, parts, info))
        occupied |= body | head
        for limb in extra:
            occupied |= limb
    original = gait_shape.insertion_index(rows, scenery=True)
    result = gait_shape.insert(
        rows, size, accepted, trace=trace, scenery=True, rule=rule
    )
    if result is rows or original == slot:
        return result
    count = len(result) - len(rows)
    order = [
        *range(slot),
        *range(original, original + count),
        *range(slot, original),
        *range(original + count, len(result)),
    ]
    return reindex(result, order)
