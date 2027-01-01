"""Check the visible support of small housings and ear-occluded toys."""

import cv2 as cv
import numpy as np


def open_surround(gray, outline):
    """Reject a local arm-like stroke embedded in a repetitive lattice."""
    h, w = gray.shape
    lo, hi = outline.min(0) * [w, h], outline.max(0) * [w, h]
    x, y = (lo + hi) * 0.5
    width, height = hi - lo
    # Inspect clear space beyond both ends of the vertical housing.
    # This leaves a horizontal strip for the supporting arm or wire.
    dx, dy = np.meshgrid(
        np.arange(-32, 33) * width / 6, np.arange(-24, 25) * height / 12
    )
    field = cv.remap(
        gray,
        (x + dx - 0.5).astype("f"),
        (y + dy - 0.5).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    background = np.concatenate((field[:11], field[37:])).astype(float)
    return bool(np.mean(background < float(field[24, 32]) + 20) < 0.05)


def supported_body(outline):
    """Without independent ears, require two of the sides and base in frame."""
    l, _ = outline.min(0)
    r, b = outline.max(0)
    return sum([l > 0, r < 1, b < 1]) >= 2


def attach_face(item):
    """Keep the eyes and nose attached when just the head moves."""
    score, parts, rule, details = item
    if [role for role, _ in parts[:2]] != ["teddy_bear", "bear_head"]:
        raise ValueError("Expected the body and head before the facial marks")
    return score, [*parts[:2], *((name, q, 1) for name, q in parts[2:])], rule, details


def supported(gray, housings, toys):
    """Apply only to the weakly resolved signal and three-mark face searches."""
    return [
        *(item for item in housings if open_surround(gray, item[1][0][1])),
        *(attach_face(item) for item in toys if supported_body(item[1][0][1])),
    ]


def place(rows, size, found, *, trace=False):
    """A complete vessel can explain the same edges as a loose quadrilateral.

    Remove only redundant anonymous panels, never another object, a bound
    component, a panel with dependents, or an independently visible surface.
    """
    from .object_shapes import reindex
    from .shape_search import insert_families

    updated = insert_families(rows, size, found, trace=trace)
    if updated is rows or not any(parts[0][0] == "cup" for _, parts, _, _ in found):
        return updated
    owned = {a["parent"] for a, _, _ in updated if "parent" in a}
    vessels = []
    keep = []
    for j, (part, outline, _) in enumerate(updated):
        shape = np.asarray(outline, dtype="f")
        if part.get("role") == "cup" and cv.isContourConvex(shape):
            vessels.append((shape, cv.contourArea(shape)))
        if (
            vessels
            and j not in owned
            and "parent" not in part
            and not part.get("role")
            and part.get("form") == "panel"
            and cv.isContourConvex(shape)
        ):
            area = cv.contourArea(shape)
            if any(
                cv.intersectConvexConvex(shape, vessel)[0] > 0.75 * max(area, target)
                for vessel, target in vessels
            ):
                continue
        keep.append(j)
    return reindex(updated, keep)
