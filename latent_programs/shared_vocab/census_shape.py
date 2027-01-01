"""Recover distant figures by measuring crowns against a reflected, finer grid.

Measurements use the same grayscale head and extent rules as the coarser
pass. The alternate grid can resolve small peaks that quantize together. Each
candidate needs its own support. The number of expected people is unknown.
"""

import cv2 as cv
import numpy as np

from . import gait_shape, march_shape

RULE = "fine reflected crown and visible upright extent"


def scan(image, shape):
    """Map the reflected grid back into the working image, including any rounding."""
    if min(image.shape[:2]) < 24:
        return []
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    longest = max(gray.shape)
    limit = 200 if longest <= 200 else 650
    scale = min(limit / longest, 1.3)
    if scale != 1:
        gray = cv.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
        )
    gray = cv.flip(gray, 1)
    peaks = gait_shape.scan(gray, minimum=2.67)
    if not len(peaks):
        return []
    checks = gait_shape.scores(gait_shape.describe(gray, peaks))
    mapped = []
    for peak, (score, bottom, width, shift) in zip(peaks, checks, strict=True):
        if score < -0.9:
            continue
        edge, x, y, d, *_ = peak
        mapped.append(
            (
                (gray.shape[1] - x) * shape[1] / gray.shape[1],
                y * shape[0] / gray.shape[0],
                d * shape[0] / gray.shape[0],
                score,
                edge,
                bottom,
                width,
                -shift,
            )
        )
    return mapped


def stance(source, shape, x, y, d, bottom, shift):
    """Run the older flank and stance comparison on the unreflected source."""
    sy, sx = np.array(source.shape[:2]) / shape
    center = (x + 0.6 * d * shift) * sx
    top = (y - 0.56 * d) * sy
    h = d * (bottom + 0.56) * sy
    measurements, _ = march_shape.measurements(
        cv.cvtColor(source, cv.COLOR_RGB2GRAY), (4.5, center - 0.5, top + h - 0.5, h)
    )
    return float(march_shape.evaluate(measurements))


def select(image, shape, candidates):
    """Measure one linked head and torso per supported, sufficiently tall peak."""
    found = []
    for x, y, d, score, edge, bottom, width, shift in candidates:
        evidence = float(score + 0.65 * (edge - 3.65))
        if evidence < 1.5 or bottom < 4.5 or d < 1.6:
            continue
        support = None
        if d > 4:
            support = stance(image, shape, x, y, d, bottom, shift)
            if support < 0:
                continue
        extent = [bottom, width, shift]
        parts = gait_shape.outline(shape, [edge, x, y, d], extent)
        if min(cv.contourArea(q.astype("f")) for _, q in parts) < 1e-6:
            continue
        found.append(
            (
                evidence,
                parts,
                {
                    "edge_score": float(edge),
                    "head_score": round(float(score), 5),
                    "stance": None if support is None else round(support, 5),
                    "visible_body_in_head_units": [round(float(v), 3) for v in extent],
                },
            )
        )
    return sorted(found, key=lambda row: -row[0])


def detect(image, shape):
    return select(image, shape, scan(image, shape))


def insert(rows, size, found, *, trace=False):
    return gait_shape.insert(rows, size, found, trace=trace, rule=RULE)
