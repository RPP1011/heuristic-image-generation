"""Verify proposed changes against measurements outside the proposal grid."""

import cv2 as cv
import numpy as np

from . import contour_feedback, repeat_feedback


def boundary(image, poly, unit):
    """Contrast across each edge, sampled at different positions and scales."""
    direction = np.roll(poly, -1, axis=0) - poly
    length = np.linalg.norm(direction, axis=1)
    normals = direction[:, ::-1] * [1, -1] / np.maximum(length[:, None], 0.01)
    points = poly[:, None] + (np.arange(1, 8) / 8)[:, None] * direction[:, None]
    width = max(0.75, 0.12 * unit)
    offsets = np.array([-2.5, -1, 1, 2.5]) * width
    grid = points[:, :, None] + normals[:, None, None, :] * offsets[:, None]
    samples = cv.remap(
        image,
        (grid.reshape(-1, 4, 2) - 0.5).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype(float)
    diff = np.linalg.norm(np.diff(samples, axis=1), axis=-1)
    quality = diff[:, 1] / (diff.sum(1) + 12)
    return quality.reshape(len(poly), -1).mean(1) * np.clip(length / unit, 0, 1)


def verified(rows, size, image, *, passes=3):
    """Select one of the unmodified outline and its bounded revisions per object."""
    ratio = np.array(image.shape[1::-1]) / np.asarray(size)
    heads = {
        a["parent"]: np.ptp(np.asarray(q)[:, 0] * ratio[0])
        for a, q, _ in rows
        if a.get("role") == "person_head" and "parent" in a
    }
    states = [rows, *contour_feedback.rounds(rows, size, image, passes=passes)]
    result = rows.copy()
    decisions = {}
    for j, (part, poly, info) in enumerate(rows):
        if all(state[j][2] == info for state in states[1:]):
            continue
        original = np.asarray(poly) * ratio
        unit = heads.get(j, np.ptp(original, axis=0).min() / 3)
        scores = []
        for state in states:
            q = np.asarray(state[j][1]) * ratio
            score = boundary(image, q, unit)
            # Require an improvement across the outline, penalizing large moves.
            penalty = np.mean(np.abs(q - original)) / unit
            scores.append(float(score.mean() - 0.18 * penalty))
        pick = int(np.argmax(scores))
        if scores[pick] - scores[0] < 0.015:
            pick = 0
        result[j] = states[pick][j]
        decisions[j] = {"pass": pick, "scores": scores}
    return result, decisions


def neighbors(rows, size, rgb, *, passes=3, minimum=0.43):
    """Require two local witnesses before a new sibling can support another."""
    return list(
        repeat_feedback.rounds(
            rows, size, rgb, passes=passes, minimum=minimum, witnesses=2
        )
    )[-1]
