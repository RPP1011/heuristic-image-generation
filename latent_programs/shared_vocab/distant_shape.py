"""Check small full-length figures where the source still resolves their heads."""

import cv2
import numpy as np

from . import profile_shape
from .group_shape import directions, rim_strength
from .object_shapes import DISTANT_RULE, FORMS, duplicate_person, layer
from .relative_shape import votes

RULE = DISTANT_RULE


def verify(gray, peak, weights):
    raw, x, y, d, patch = peak
    if (
        not 0.55 * d <= x <= gray.shape[1] - 0.55 * d
        or not 0.5 * d <= y <= len(gray) - 1.6 * d
    ):
        return
    shoulder = float((patch[7:] * weights[7:]).sum())
    if shoulder <= 0.68:
        return
    relative = float(votes(gray, x, y, d).sum())
    if raw + 0.18 * relative <= 3.93:
        return
    up, *others = directions(gray, x, y, d)
    gap = up - max(others)
    if gap <= 0.68 or rim_strength(gray, x, y, d) >= 5:
        return
    shapes, support, sides, legs, standing = profile_shape.fit_body(gray, x, y, d)
    if not standing or support <= 0.17 or min(sides) <= 0.25:
        return
    strengths, aligned = profile_shape.align(gray, x, y, d)
    agreement = (
        0.5 * (raw + np.mean(strengths))
        + 0.12 * relative
        + 0.06 * aligned
        + 0.16 * support
        + 0.2 * sum(sides)
    )
    balance = (
        0.35 * (min(sides) - 0.5) + 0.25 * (shoulder - 1) + 0.3 * (max(sides) - 0.75)
    )
    score = float(agreement + balance + 0.15 * np.log(d / 10))
    if score >= 4.95:
        return (
            score,
            shapes,
            {
                "orientation_gap": round(gap, 5),
                "scale_votes": np.round(strengths, 5).tolist(),
                "flank_support": sides.round(4).tolist(),
                "stance_support": round(float(legs), 4),
            },
        )


def search(native):
    """Search six scales on a 320 pixel frame. Upsampling supplies no new evidence."""
    if max(native.shape) < 320 or min(native.shape) < 0.15 * max(native.shape):
        return
    ratio = 320 / max(native.shape)
    gray = cv2.resize(native, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    a, b = profile_shape.tables()
    weights = b + 0.35 * a
    peaks = profile_shape.candidates(
        gray, weights, minimum=3.74, limit=None, scales=profile_shape.SCALES[2:8]
    )
    return gray, weights, peaks


def propose(native, *, scan=None):
    if scan is None:
        scan = search(native)
    if scan is None:
        return
    gray, weights, peaks = scan
    for peak in peaks:
        result = verify(gray, peak, weights)
        if result is None:
            continue
        score, parts, details = result
        yield score, [(r, q / gray.shape[1::-1]) for r, q in parts], details


def contained(rows, parts, size):
    """A tiny head and both leg centers inside a torso suggest a clothing detail."""
    samples = [np.asarray(q).mean(0) for _, q in parts[1:]]
    for p, q, _ in rows:
        if p.get("role") != "person":
            continue
        poly = np.asarray(q, "f")
        if all(
            cv2.pointPolygonTest(poly, tuple(point * size), False) >= 0
            for point in samples
        ):
            return True
    return False


def append(items, candidates, *, rule=RULE):
    """Use the same head suppression and child transforms at both resolutions."""
    added = 0
    for score, parts, details in sorted(candidates, key=lambda rec: -rec[0]):
        if len(items.rows) + len(parts) > 96 or duplicate_person(
            items.rows, np.asarray(parts[1][1]) * items.size
        ):
            continue
        if contained(items.rows, parts, items.size):
            continue
        root = items.add(
            "person",
            FORMS["person"],
            np.asarray(parts[0][1]) * items.size,
            rule,
            fit=round(score, 5),
            uncertain=True,
            **details,
        )
        if root is None:
            continue
        for role, q in parts[1:]:
            items.add(
                role,
                FORMS[role],
                np.asarray(q) * items.size,
                rule,
                root,
                uncertain=True,
            )
        added += 1
    if added:
        items.rows = layer(items.rows)
    return added
