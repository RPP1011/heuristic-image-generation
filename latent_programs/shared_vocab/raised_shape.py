"""Corroborate a proposed open toilet using measurements at its attachments.

The proposal stage pairs nearby ellipses. Here the gap between them and
the continuity around the seat must agree with the proposed interpretation.
Use the original, unpadded grayscale frame and the unrounded candidate parts.
"""

import cv2 as cv
import numpy as np


def sample(gray, xy):
    return cv.remap(
        gray, xy.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


def rim_evidence(gray, opening):
    """Compare variation along the lip to contrast across the opening.

    The two quarter-turn landmarks of a 12-point projected circle define
    the sampling axes. Adjacent rays differ by 7.5 degrees. A rectangular
    cavity or a collection of unrelated edges breaks this narrow band.
    """
    center = opening.mean(0)
    a, b = opening[[0, 3]] - center
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rays = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    radii = np.array([0.2, 0.4, 0.6, 1.2, 1.25, 1.30, 1.35])
    values = sample(gray, center + radii[:, None, None] * rays)
    inside = values[:3].mean()
    lip = values[3:]
    rise = lip.mean() - inside
    tangential = np.abs(lip - np.roll(lip, 2, axis=1)).mean()
    if rise > 12 and 3 * tangential < rise:
        return inside, rise
    return None


def hinge(gray, opening, rim, lid, inside, rise):
    """Look for a connected strip from the lip to a nearby lid margin.

    Search neighboring boundary pairs, since an oblique view can move
    the visible hinge well away from the line between the two centers.
    """
    scale = np.ptp(opening, axis=0).max()
    dist = np.linalg.norm(rim[:, None] - lid, axis=2)
    i, j = np.where(dist < 0.3 * scale)
    if not len(i):
        return False
    # Step inward from both silhouettes, clear of exterior background.
    a = 0.82 * rim[i] + 0.18 * opening.mean(0)
    b = 0.75 * lid[j] + 0.25 * lid.mean(0)
    t = np.linspace(0, 1, 15)[:, None]
    paths = a[:, None] + t * (b - a)[:, None]
    # At least one short path should cross no opening or deep gap.
    return bool(np.max(sample(gray, paths).min(axis=1)) > inside + 0.15 * rise)


def flank_width(gray, contour):
    """Find opposed contour transitions across several horizontal cuts."""
    x, y = contour.mean(0)
    w, h = np.ptp(contour, axis=0)
    t = np.arange(0.1, 1.41, 0.05)
    offsets = np.linspace(-0.24, 0.24, 7)[:, None]
    distances = []
    for direction in (-1, 1):
        coords = np.stack(
            np.broadcast_arrays(x + direction * w * t, y + h * offsets), axis=-1
        )
        profile = sample(gray, coords).mean(0)
        fall = profile[:-4] - profile[4:]
        index = fall.argmax()
        if fall[index] < 15:
            return None
        distances.append(t[index + 2] * w)
    if max(distances) > 1.6 * min(distances):
        return None
    return sum(distances)


def verified(gray, parts):
    """Second-stage check for candidates that passed basin_shape.verify."""
    p = {role: np.asarray(q, dtype="f") for role, q in parts}
    if "toilet_drain" in p:
        return True
    if not {"toilet_lid", "toilet_opening"}.issubset(p):
        return False
    g = gray.astype("f")
    opening = p["toilet_opening"]
    if "toilet_base" in p:
        # An illuminated bowl can reverse aperture polarity in a frontal
        # view. Require a narrowing measured on both sides of the pedestal.
        body = flank_width(g, opening)
        foot = flank_width(g, p["toilet_base"])
        return bool(body and foot and 0.25 * body < foot < 0.8 * body)
    if "toilet_rim" not in p or opening.shape != (12, 2):
        return False
    evidence = rim_evidence(g, opening)
    return evidence is not None and hinge(
        g, opening, p["toilet_rim"], p["toilet_lid"], *evidence
    )
