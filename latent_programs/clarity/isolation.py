"""Rank individual annotated cutouts using metadata only.

Box overlap is a proxy for visual clutter. It cannot establish which object
is in front, and polygon count need not equal the number of visible parts.
"""

import math
from itertools import pairwise

from regions.fit import quality


def _box(record):
    try:
        x, y, w, h = map(float, record["bbox"])
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    if not all(map(math.isfinite, (x, y, w, h, x + w, y + h))) or min(w, h) <= 0:
        return None
    return x, y, x + w, y + h


def _polygon(poly):
    if not isinstance(poly, (list, tuple)) or len(poly) < 6 or len(poly) % 2:
        return False
    try:
        if not all(map(math.isfinite, poly)):
            return False
        # Signed shoelace area, with the final edge back to the first point.
        area = sum(
            poly[i - 2] * poly[i + 1] - poly[i - 1] * poly[i]
            for i in range(0, len(poly), 2)
        )
        return math.isfinite(area) and area != 0
    except (TypeError, OverflowError):
        return False


def _union_area(boxes):
    """Exact area of the union of the usually few intersecting rectangles."""
    if not boxes:
        return 0.0
    if len(boxes) == 1:
        x, y, right, bottom = boxes[0]
        return (right - x) * (bottom - y)
    edges = sorted({v for x, _, r, _ in boxes for v in (x, r)})
    vertical = sorted(boxes, key=lambda box: box[1])
    area = 0.0
    for lo, hi in pairwise(edges):
        end = -math.inf
        for x, y, r, b in vertical:
            if x < hi and r > lo and b > end:
                area += (hi - lo) * (b - max(y, end))
                end = b
    return area


def score(a, im, neighbors):
    """Return a nonnegative quality and inspectable JSON-native diagnostics.

    Rank within a category. Keep the original minimum of 21 px on each
    side and 900 px² of foreground. No extra aspect or fill cutoff applies.
    """
    seg = a.get("segmentation")
    pieces = len(seg) if isinstance(seg, (list, tuple)) else 0
    info = {
        "clipped": False,
        "pieces": pieces,
        "overlap": 0.0,
        "margin_px": 0.0,
        "neighbors": 0,
        "peer_pressure": 0.0,
        "base": 0.0,
    }
    box = _box(a)
    if box is None:
        return 0.0, info
    try:
        width, height, area = map(float, (im["width"], im["height"], a["area"]))
    except (TypeError, ValueError, KeyError, OverflowError):
        return 0.0, info
    if (
        not all(map(math.isfinite, (width, height, area)))
        or min(width, height, area) <= 0
    ):
        return 0.0, info
    x, y, r, b = box
    w, h = r - x, b - y
    clearance = min(x, y, width - r, height - b)
    info.update(
        margin_px=clearance, clipped=x < 2 or y < 2 or r >= width - 2 or b >= height - 2
    )
    if (
        a.get("iscrowd", 0)
        or clearance < -1
        or not pieces
        or area > (w + 1) * (h + 1)
        or not all(map(_polygon, seg))
    ):
        return 0.0, info
    base = float(
        quality(
            {"bbox": (x, y, w, h), "area": area, "segmentation": seg},
            {"width": width, "height": height},
        )
    )
    if not base:
        return 0.0, info

    intersections = []
    peer = 0.0
    for other in neighbors:
        if other is a or (a.get("id") is not None and other.get("id") == a["id"]):
            continue
        bounds = _box(other)
        if bounds is None:
            continue
        u, v, s, t = bounds
        left, top, right, bottom = max(x, u), max(y, v), min(r, s), min(b, t)
        if left < right and top < bottom:
            intersections.append((left, top, right, bottom))
        if (
            a.get("category_id") is not None
            and other.get("category_id") == a["category_id"]
        ):
            gap = math.hypot(max(0, left - right) / w, max(0, top - bottom) / h)
            relative_size = min(1.0, math.sqrt((s - u) * (t - v) / (w * h)))
            peer = max(peer, relative_size / (1 + 4 * gap))
    overlap = min(1.0, _union_area(intersections) / (w * h))
    info.update(
        base=base, overlap=overlap, neighbors=len(intersections), peer_pressure=peer
    )
    # Reduce the base fill exponent from 0.40 to 0.15. A diagonal or
    # hollow object can occupy little of a perfectly good bounding box.
    fill = min(1.0, area / (w * h))
    padding = max(0.0, min(1.0, clearance / max(8.0, 0.07 * max(w, h))))
    value = (
        base
        * fill ** (-0.25)
        * (0.55 + 0.45 * padding)
        * math.exp(-2.5 * overlap)
        / (1 + peer)
    )
    return float(value), info
