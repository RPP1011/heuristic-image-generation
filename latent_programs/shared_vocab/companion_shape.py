"""Experimental search for an upright companion beside a verified cat.

A turned head can place the muzzle off the ear midline. Keep the crown
fixed while allowing the lower face to move, then require independent
evidence of a tall torso underneath. This branch never starts a detection
on its own. Its weaker votes should not be used as global thresholds.
"""

import cv2 as cv
import numpy as np

from .animal_body import consensus
from .feline import G, align, face, pyram, score_pair, tables


def _peaks(gray, coarse, reflected):
    """Return maxima in the original frame, including weaker responses."""
    source = gray[:, ::-1] if reflected else gray
    for level, width in pyram(source):
        values = cv.matchTemplate(level, coarse, cv.TM_CCORR)
        maxima = cv.dilate(values, np.ones((3, 3), "u1"))
        for a, b in np.argwhere((values == maxima) & (values > 1.27)):
            x, y = (np.array([b, a]) - 3 + (G - 1) / 2) * width / G
            if reflected:
                x = gray.shape[1] - 1 - x
            if min(x, y, gray.shape[1] - x, gray.shape[0] - y) > 0.31 * width:
                yield float(values[a, b]), float(x), float(y), width


def _paired(gray, coarse):
    """Only test distinct seeds supported by both sampling lattices."""
    direct = sorted(_peaks(gray, coarse, False), reverse=True)
    mirrored = sorted(_peaks(gray, coarse, True), reverse=True)
    seen = []
    for a in direct:
        _, x, y, w = a
        if any(np.hypot(x - u, y - v) < 0.5 * w for u, v in seen):
            continue
        for b in mirrored:
            _, u, v, d = b
            if abs(np.log(w / d)) <= 0.28 and np.hypot(x - u, y - v) <= 0.15 * w:
                seen.append((x, y))
                yield tuple((p + q) / 2 for p, q in zip(a, b, strict=True))
                break


def _fit(gray, x, y, width, angle, fine):
    """Measure crown and two ear bases, then translate only the lower rows."""
    grid = align(gray, x, y, width, angle)
    upper = (fine[:5] * grid[2:7, 2 : 2 + G]).sum(2)
    votes = [float(a.sum()) for a in (upper[:, :5], upper[:, 7:], upper[:, 5:7])]
    if min(votes[:2]) < 0.18:
        return
    # The alignment includes a two-cell margin. Stay inside the measured grid.
    lower = np.array([(fine[5:] * grid[7 : 2 + G, k : k + G]).sum(2) for k in range(5)])
    k = int(lower.sum((1, 2)).argmax())
    votes.extend([float(lower[k, :5].sum()), float(lower[k, 5:].sum())])
    if votes[3] < 1.0 or sum(votes) < 1.28:
        return
    ears = score_pair(face(gray, x, y, width, angle))
    support = [ear[0] for ear in ears]
    if min(support) < 20 or sum(support) < 50:
        return
    return {
        "center": [x, y],
        "size": width,
        "angle": angle,
        "ears": ears,
        "votes": votes,
        "refined": sum(votes),
        "offset_cells": k - 2,
    }


def _fits(gray, seed, reference, fine):
    raw, x, y, w = seed
    for scale in (1.0, 1.25, 1.5, 1.75):
        width = w * scale
        if not 0.53 * reference < width < 1.75 * reference:
            continue
        if (
            min(x, gray.shape[1] - x) < 0.38 * width
            or y < 0.35 * width
            or gray.shape[0] - y < 0.74 * width
        ):
            continue
        for offset in (-0.08, 0.04, 0.16):
            for angle in (-0.22, 0.0, 0.22):
                fit = _fit(gray, x, y + offset * w, width, angle, fine)
                if fit is not None:
                    yield dict(fit, raw=raw, coarse=raw, score=raw + fit["refined"])


def nearby(gray, accepted):
    """Yield additional head observations and attached upright body polygons.

    accepted contains ordinary detections. A companion cannot seed another
    companion. Positive offset_cells points right in the rotated face chip.
    """
    if not accepted or min(gray.shape) < 24:
        return
    coarse, fine = tables()
    seen = list(accepted)
    for seed in _paired(gray, coarse):
        _, x, y, w = seed
        if any(
            np.hypot(x - u, y - v) < 0.68 * max(w, q["size"])
            for q in seen
            for u, v in [q["center"]]
        ):
            continue
        for first in accepted:
            if "offset_cells" in first:
                continue
            u, v = first["center"]
            reference = first["size"]
            radius = max(w, reference)
            if abs(x - u) < 0.85 * radius or abs(y - v) > 0.95 * radius:
                continue
            hit = max(
                _fits(gray, seed, reference, fine),
                key=lambda q: q["score"],
                default=None,
            )
            if hit is None:
                continue
            cx, cy = hit["center"]
            body = consensus(gray, cx, cy, hit["size"])
            if body is None:
                continue
            # The enclosing silhouette must descend from the new head.
            if body[:, 1].max() - cy <= 1.05 * hit["size"] or np.ptp(
                body[:, 1]
            ) <= 1.25 * np.ptp(body[:, 0]):
                continue
            if any(
                np.linalg.norm(body.mean(0) - q["center"]) < 0.95 * q["size"]
                for q in seen
            ):
                continue
            seen.append(hit)
            yield hit, body
            break
