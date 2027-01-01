"""Reconcile a connected silhouette with a separately measured crown."""

import cv2
import numpy as np

from .object_shapes import FORMS, layer
from .profile_shape import align, directional_fit, fit_body

SILHOUETTE = "narrow head, torso and tapering stance"
ATTACHED = "independent crown on a connected silhouette"


def locate(gray, polygon, peaks):
    """Allow the silhouette to begin below the crown, including at the neck."""
    body = np.asarray(polygon, "f")
    x, y = body.min(0)
    w, h = np.ptp(body, axis=0)
    best = None
    for raw, u, v, d, _ in peaks:
        if not 0.09 * h < d < 0.4 * h:
            continue
        if not (x - 0.3 * d < u < x + w + 0.3 * d and y - 0.85 * d < v < y + 0.3 * h):
            continue
        dist = cv2.pointPolygonTest(body, (float(u), float(v)), True)
        if dist < -0.87 * d:
            continue
        cost = (
            max(0, -dist / d)
            + 0.6 * abs((v - y) / d - 0.52)
            + 0.32 * abs(np.log(d * 6.5 / h))
        )
        value = float(raw - 0.66 * cost)
        if value >= 3.5 and (best is None or value > best[0]):
            best = (value, u, v, d, cost)
    if best is None:
        return
    score, u, v, d, cost = best
    strengths, relative = align(gray, u, v, d)
    gap = strengths[1] - max(directional_fit(gray, u, v, d, t)[0] for t in (1, 2, 3))
    if gap <= 0.5 or np.mean(strengths) < 3.35 or cost > 0.8 or relative < -1.5:
        return
    return score, u, v, d, gap


def trim(poly, x, y, d):
    """Cut at the base of the head only if the removed tip fits the crown."""
    line = y + 0.32 * d
    cap = poly[poly[:, 1] < line]
    if not len(cap) or np.max(abs(cap[:, 0] - x)) > 0.72 * d or min(cap[:, 1]) < y - d:
        return poly
    keep = []
    for a, b in zip(np.roll(poly, 1, axis=0), poly):
        if (a[1] < line) != (b[1] < line):
            keep.append(a + (b - a) * ((line - a[1]) / (b[1] - a[1])))
        if b[1] >= line:
            keep.append(b)
    if len(keep) > 12:
        # Preserve the neck intersections and simplify the least sharp other bend.
        while len(keep) > 12:
            q = np.array(keep)
            a, b = q - np.roll(q, 1, axis=0), q - np.roll(q, -1, axis=0)
            loss = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            loss[abs(q[:, 1] - line) < 1e-5] = np.inf
            keep.pop(int(loss.argmin()))
    return np.array(keep) if len(keep) >= 3 else poly


def attach(gray, items, peaks):
    """One head authorizes one contour. Repeated cuts of it share that claim."""
    if not peaks:
        return 0, 0
    scale = items.size / gray.shape[1::-1]
    claims = []
    occupied = {
        p.get("parent") for p, _, _ in items.rows if p.get("role") == "person_head"
    }
    for j, (p, q, t) in enumerate(items.rows):
        if t["rule"] != SILHOUETTE or j in occupied:
            continue
        poly = np.round(q / scale, 3)
        test = locate(gray, poly, peaks)
        if test is not None:
            claims.append((*test, j, poly))
    # Earlier articulated poses can have exactly the same crown as an
    # overlapping outline. Never attach another copy to a second parent.
    existing = [
        np.asarray(q) / scale
        for p, q, _ in items.rows
        if p.get("role") == "person_head"
    ]
    used = []
    removed = set()
    for score, u, v, d, gap, j, poly in sorted(claims, key=lambda r: -r[0]):
        if any(
            np.linalg.norm(q.mean(0) - [u, v]) < 0.55 * min(d, np.ptp(q[:, 0]))
            for q in existing
        ):
            removed.add(j)
            continue
        if any(np.hypot(u - x, v - y) < 0.7 * max(d, r) for x, y, r in used):
            removed.add(j)
            continue
        if len(items.rows) >= 96:
            continue
        head = fit_body(gray, u, v, d)[0][1][1]
        idx = items.add(
            "person_head",
            FORMS["person_head"],
            head * scale,
            ATTACHED,
            j,
            fit=round(score, 5),
            orientation_gap=round(float(gap), 4),
            uncertain=True,
        )
        if idx is not None:
            part, _, trace = items.rows[j]
            items.rows[j] = (part, trim(poly, u, v, d) * scale, trace)
            used.append((u, v, d))
    if removed:
        items.rows = layer(items.rows, removed)
    return len(used), len(removed)
