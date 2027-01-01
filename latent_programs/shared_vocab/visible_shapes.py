"""Finish measurements that explicitly validate the visible perimeter."""

from . import fixture_shape, gait_shape, panel_order, stroll_shape
from .shape_search import insert_families


def foreground(rows, size, found, *, trace=False):
    """Complete rims and closed shafts can lie over coarser foreground estimates."""
    if not found:
        return rows
    if trace:
        found = [
            (score, parts, rule, {"method": "RGB rules", **details})
            for score, parts, rule, details in found
        ]
    return insert_families(rows, size, found, trace=trace, foreground=True)


def behind_trim(rows):
    """An anonymous pane should not hide the fitted divider or a matching frame."""
    import cv2 as cv
    import numpy as np

    from .object_shapes import reindex

    owned = {a["parent"] for a, _, _ in rows if "parent" in a}
    window = []
    trim = []
    shifts = {}
    for j, (a, q, _) in enumerate(rows):
        if "parent" in a:
            continue
        role = a.get("role")
        if role == "window":
            window.append(np.asarray(q, dtype="f"))
        elif role in ("picture_frame", "window_mullion") and j not in owned:
            trim.append((j, role, np.asarray(q, dtype="f")))
        elif not role and a.get("form") == "panel" and j not in owned and trim:
            patch = np.asarray(q, dtype="f")
            if not cv.isContourConvex(patch):
                continue
            area = cv.contourArea(patch)
            center = tuple(float(x) for x in patch.mean(0))
            for k, name, poly in trim:
                if not cv.isContourConvex(poly):
                    continue
                size = cv.contourArea(poly)
                if min(area, size) <= 0:
                    continue
                overlap = cv.intersectConvexConvex(patch, poly)[0]
                if name == "picture_frame":
                    supported = overlap >= 0.8 * max(area, size)
                else:
                    middle = tuple(float(x) for x in poly.mean(0))
                    supported = overlap >= 0.05 * size and any(
                        cv.pointPolygonTest(w, center, False) >= 0
                        and cv.pointPolygonTest(w, middle, False) >= 0
                        for w in window
                    )
                if supported:
                    shifts[j] = k
                    break
    if not shifts:
        return rows
    order = sorted(range(len(rows)), key=lambda i: (shifts.get(i, i), i not in shifts))
    return reindex(rows, order)


def place(
    rows, size, gray, image, fittings, items, people, *, trace=False, windows=True
):
    """Share insertion, attachment and depth handling with the structural audit."""
    updated = insert_families(rows, size, fittings, trace=trace)
    if windows:
        updated = fixture_shape.order(updated, size, gray, image)
        if updated is not rows:
            updated = behind_trim(updated)
    updated = gait_shape.insert(
        updated, size, people, trace=trace, rule=stroll_shape.RULE
    )
    if updated is not rows:
        updated = panel_order.order(updated, size)
    return foreground(updated, size, items, trace=trace)


def refine(rows, size, gray, image, *, trace=False, upright_windows=None):
    from . import ball_shape, ladle_shape

    balls = ball_shape.detect(gray, image)
    if upright_windows is None:
        upright_windows = stroll_shape.measurements(image, gray.shape, rows, size)
    people = stroll_shape.from_measurements(
        image, gray.shape, rows, size, balls, upright_windows
    )
    items = [*ladle_shape.detect(gray, image), *balls]
    return place(
        rows,
        size,
        gray,
        image,
        fixture_shape.detect(gray, image),
        items,
        people,
        trace=trace,
    )
