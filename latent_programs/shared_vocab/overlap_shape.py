"""Resolve a small figure competing with a measured dial, bowl or wheel."""

import cv2 as cv
import numpy as np

from .object_shapes import MARCH_RULE, reindex


def inside(point, poly):
    return (
        cv.pointPolygonTest(np.asarray(poly, "f"), tuple(map(float, point)), False) >= 0
    )


def conflict(body, head, obstacles, standing):
    """Compare component geometry. Mere overlap with another object is common."""
    center = (head.min(0) + head.max(0)) / 2
    size = np.ptp(head, axis=0)
    for role, poly in obstacles:
        extent = np.ptp(poly, axis=0)
        mid = (poly.min(0) + poly.max(0)) / 2
        if np.min(extent) <= 0:
            continue
        # A circular dial and the proposed head occupy the same patch.
        if (
            role == "clock_face"
            and np.all(np.abs(mid - center) < 0.25 * extent)
            and np.all((0.6 * extent < size) & (size < 1.5 * extent))
        ):
            return "coincident dial"
        if standing:
            continue
        if (
            role == "bowl"
            and extent[0] > 4 * size[0]
            and all(inside(v, poly) for v in np.vstack([head, body]))
        ):
            return "inside vessel"
        if role == "wheel" and inside(mid, body):
            # A rider can be over a wheel. The more specific contradiction
            # is a whole short torso centered on a wheel with no lower limbs.
            radius = extent * 0.5
            offset = (center - mid) / radius
            if (
                abs(offset[0]) < 0.45
                and -1.65 < offset[1] < -0.65
                and size[0] < radius[0]
                and np.ptp(body[:, 1]) < 1.25 * extent[1]
            ):
                return "torso on axle"


def repeated_bodies(rows, rejected):
    """Check whole silhouettes when head estimates disagree across scales."""
    roots = {}
    shapes = {}
    crowns = {}
    upright = set()
    for i, (part, polygon, trace) in enumerate(rows):
        if part.get("role") == "person":
            if i in rejected:
                continue
            roots[i] = i
            shapes[i] = [polygon]
            rule = trace.get("rule") if isinstance(trace, dict) else trace
            if rule == MARCH_RULE:
                upright.add(i)
        elif part.get("parent") in roots:
            owner = roots[i] = roots[part["parent"]]
            shapes[owner].append(polygon)
            if part.get("role") == "person_head":
                crowns[owner] = np.mean(polygon, axis=0)
    if not upright:
        return
    bounds = {}
    for i in crowns:
        points = np.vstack(shapes[i])
        bounds[i] = (points.min(0), points.max(0))
    # Keep the more complete figure when both proposals occupy the same
    # vertical column. Preserve distinct rows in a crowd or seated pair.
    keep = []
    for i in sorted(bounds, key=lambda k: bounds[k][0][1] - bounds[k][1][1]):
        a, b = bounds[i]
        for j in keep:
            if i not in upright and j not in upright:
                continue
            c, d = bounds[j]
            inter = np.maximum(0, np.minimum(b, d) - np.maximum(a, c)).prod()
            union = (b - a).prod() + (d - c).prod() - inter
            if inter <= 0 or inter < 0.45 * union:
                continue
            if np.all(
                abs(crowns[i] - crowns[j]) < [0.75, 0.25] * np.minimum(b - a, d - c)
            ):
                rejected[i] = "same standing silhouette"
                break
        else:
            keep.append(i)


def resolve(items):
    obstacles = [
        (p["role"], np.asarray(q))
        for p, q, _ in items.rows
        if p.get("role") in ("clock_face", "bowl", "wheel")
    ]

    legs = {p.get("parent") for p, _, _ in items.rows if p.get("role") == "leg"}
    rejected = {}
    for p, h, _ in items.rows:
        if p.get("role") != "person_head" or "parent" not in p:
            continue
        j = p["parent"]
        t, body, _ = items.rows[j]
        if t.get("role") != "person":
            continue
        cause = conflict(np.asarray(body), np.asarray(h), obstacles, j in legs)
        if cause:
            rejected[j] = cause
    repeated_bodies(items.rows, rejected)
    if rejected:
        drop = set(rejected)
        order = []
        for j, (part, _, _) in enumerate(items.rows):
            if j in drop or part.get("parent") in drop:
                drop.add(j)
            else:
                order.append(j)
        items.rows = reindex(items.rows, order)
    return rejected
