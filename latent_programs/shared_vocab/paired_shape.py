"""Rescue a rejected person only when two spatial searches corroborate it.

The original and reflected image checks keep the same crown hypothesis.
Four displaced hypotheses ask whether the apparent support is localized.
"""

import cv2 as cv
import numpy as np

from . import company_shape, figure_shape, gait_shape, near_shape, peer_shape
from .object_shapes import duplicate_person

RULE = "crown and upright window with localized torso support"


def links(frame, peaks, extents, shape, windows):
    """Pair each head with one whole-body hypothesis at a compatible scale."""
    if not len(windows):
        return
    scale = np.array(shape[::-1]) / frame[::-1]
    score, x, top, height = np.asarray(windows).T
    for peak, estimate in zip(peaks, extents, strict=True):
        raw, cx, cy, diameter = peak[:4]
        cx, cy = np.array([cx, cy]) * scale
        diameter *= scale[1]
        dx = (x - cx) / diameter
        dy = (top + 0.09 * height - cy) / diameter
        change = np.log(height / (diameter * 7.1))
        distance = np.sqrt(dx**2 + dy**2 + 3 * change**2)
        k = np.argmax(score - distance)
        if distance[k] > 1.15:
            continue
        if raw + 0.46 * estimate[0] + score[k] - 0.5 * distance[k] < 3.37:
            continue
        # A strong window can explain a discrepancy in apparent size.
        extent = estimate[1:]
        if score[k] > 0.6 and abs(change[k]) > 0.25:
            extent = [
                (top[k] + height[k] - cy) / diameter,
                gait_shape.BODY_WIDTH * np.exp(change[k]),
                dx[k],
            ]
        yield peak, extent, score[k]


def _scores(g, peaks):
    measured = gait_shape.describe(g, peaks)
    values = figure_shape.features(peaks, measured, figure_shape.describe(g, peaks))
    return np.array(near_shape.evaluate(values, figure_shape.rules()))


def localize(g, peak):
    """Keep head descriptors fixed while testing their position against the torso."""
    normal = _scores(g, peak[None])[0]
    other = peak.copy()
    other[1] = g.shape[1] - other[1]
    reflected = _scores(cv.flip(g, 1), other[None])[0]
    probes = np.tile(peak, (4, 1))
    probes[:, 1:3] += peak[3] * np.array([[-1.4, 0], [1.4, 0], [0, -1.4], [0, 1.4]])
    displaced = _scores(g, probes).max()
    return 0.5 * (normal + reflected), displaced


def detect(rows, size, shape, scan, extents, windows, *, control=False):
    g, peaks = scan
    if g is None or not len(peaks) or not len(extents):
        return []
    accepted = []
    for peak, extent, support in links(g.shape, peaks, extents, shape, windows):
        parts = gait_shape.outline(g.shape, peak, extent)
        if duplicate_person(rows, parts[1][1] * size) or company_shape.covered(
            rows, size, parts
        ):
            continue
        if not peer_shape.unobstructed(rows, size, shape, parts):
            continue
        actual, displaced = localize(g, peak)
        if control:
            score = actual + 0.4 * support
        else:
            if actual - displaced < 0.75:
                continue
            score = actual + 0.4 * support - 0.2 * displaced
        if score >= 2:
            accepted.append(
                (
                    float(score),
                    parts,
                    {
                        "body_window": float(support),
                        "centered": float(actual),
                        "shifted": float(displaced),
                        "extent": np.round(extent, 4).tolist(),
                    },
                )
            )
    return sorted(accepted, key=lambda v: -v[0])


def insert(rows, size, people, *, trace=False):
    return gait_shape.insert(rows, size, people, trace=trace, rule=RULE)
