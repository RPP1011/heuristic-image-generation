"""Resolve scene order for enclosing frames and readable signs."""

import cv2 as cv
import numpy as np

from .object_shapes import reindex
from .wayside_shape import RULE as LETTERED_SIGN

SURFACES = {
    "wall",
    "ground",
    "ceiling",
    "sky",
    "water",
    "floor",
    "road",
    "building",
    "window",
    "book_group",
    "dining_table",
    "canopy",
}


def enclosures(rows, size=(160, 160)):
    """Find frames that cover a whole independent object, including descendants."""
    children = {}
    panels = []
    roots = []
    signs = []
    foliage = []
    for j, (part, poly, evidence) in enumerate(rows):
        if "parent" in part:
            children.setdefault(part["parent"], []).append(j)
        elif part.get("role"):
            if part["role"] == "stop_sign":
                rule = evidence.get("rule") if isinstance(evidence, dict) else evidence
                if rule == LETTERED_SIGN:
                    signs.append((j, np.mean(poly, axis=0).tolist()))
            if signs and part["role"] == "canopy":
                foliage.append(j)
            if part["role"] not in SURFACES:
                roots.append(j)
        elif roots and part.get("form") == "panel":
            panels.append(j)
    shifts = {}
    for j in panels:
        if j in children:
            continue
        frame = np.asarray(rows[j][1], dtype="f")
        if not cv.isContourConvex(frame):
            continue
        for k in roots:
            if k >= j:
                break
            family = [k]
            for idx in family:
                family.extend(children.get(idx, ()))
            shape = np.vstack([rows[n][1] for n in family])
            # A tiny mark within a larger surface is weak evidence for depth.
            extent = np.ptp(shape, axis=0)
            if max(extent) < 0.1 * max(size) or np.prod(extent) < 0.01 * cv.contourArea(
                frame
            ):
                continue
            if all(
                cv.pointPolygonTest(frame, (float(x), float(y)), False) >= 0
                for x, y in shape
            ):
                shifts[j] = k
                break
    # The lettering was measured at the center. A coarse foliage estimate
    # cannot occupy that same point in front of a readable sign.
    for j in foliage:
        if j in children:
            continue
        patch = np.asarray(rows[j][1], dtype="f")
        for k, center in signs:
            if k < j and cv.pointPolygonTest(patch, center, False) >= 0:
                shifts[j] = k
                break
    return shifts


def order(rows, size=(160, 160)):
    """Move only unowned surface estimates. Preserve object and child order."""
    shifts = enclosures(rows, size)
    if not shifts:
        return rows
    positions = sorted(
        range(len(rows)), key=lambda i: (shifts.get(i, i), i not in shifts)
    )
    return reindex(rows, positions)
