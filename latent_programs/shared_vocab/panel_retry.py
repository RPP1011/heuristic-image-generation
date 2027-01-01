"""Test a second measurement scale for otherwise unnamed photographic panels."""

import cv2 as cv
import numpy as np

from . import frames, workstation_shape
from .object_shapes import reindex


def overlap(a, b):
    """Polygon IoU of two independently measured convex panel outlines."""
    a, b = np.asarray(a, dtype="f"), np.asarray(b, dtype="f")
    if not cv.isContourConvex(a) or not cv.isContourConvex(b):
        return 0.0
    area = cv.intersectConvexConvex(a, b)[0]
    return area / max(1.0, cv.contourArea(a) + cv.contourArea(b) - area)


def retry(rows, size, rgb, gray):
    """Recheck a live frame with a fresh thumbnail, retaining native context."""
    if not rows or any(p.get("role") or "parent" in p for p, _, _ in rows):
        return rows
    native = [
        j
        for j, (p, q, _) in enumerate(rows)
        if p.get("form") == "panel" and len(q) == 4
    ]
    if not native or len(rows) >= 96:
        return rows
    source = [({"form": "panel"}, q, {}) for q, _ in frames.detect(rgb)]
    verified = workstation_shape.refine(
        source, np.array(gray.shape[::-1]), gray, trace=True
    )
    if verified is source:
        return rows
    factor = np.asarray(size) / gray.shape[::-1]
    result = rows.copy()
    children = {}
    for p, q, details in verified:
        if p.get("role") != "display":
            continue
        case, frame, evidence = verified[p["parent"]]
        score, j = max(
            (
                (overlap(rows[k][1], frame * factor), k)
                for k in native
                if k not in children
            ),
            default=(0, None),
        )
        if score < 0.5 or len(result) >= 96:
            continue
        note = {
            "scale_iou": round(score, 4),
            "second_scale": list(map(int, gray.shape[::-1])),
        }
        result[j] = (case, frame * factor, {**evidence, **note})
        children[j] = len(result)
        result.append(({**p, "parent": j}, q * factor, {**details, **note}))
    if not children:
        return rows
    order = [
        k
        for j in range(len(rows))
        for k in ([j, children[j]] if j in children else [j])
    ]
    return reindex(result, order)
