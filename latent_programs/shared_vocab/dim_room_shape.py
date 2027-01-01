"""Restore visible glazing when an earlier generic quad repeats pane geometry."""

import cv2 as cv
import numpy as np

from .object_shapes import reindex


def _edges(g, quad):
    """Follow the observed perspective, sampling both sides of each edge."""
    p = np.roll(quad, -1, axis=0)
    unit = (p - quad) / np.maximum(1, np.linalg.norm(p - quad, axis=1))[:, None]
    normals = np.stack([unit[:, 1], -unit[:, 0]], 1)
    steps = np.linspace(0.1, 0.9, 24)[None, :, None]
    centers = (1 - steps) * quad[:, None] + steps * p[:, None]
    coords = centers[:, :, None] + normals[:, None, None] * np.arange(-4, 5)[:, None]
    x, y = coords.reshape(-1, 9, 2).transpose(2, 0, 1).astype("f")
    vals = cv.remap(g, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(
        4, 24, 9
    )
    # Consistency of polarity along an upright or a sill rejects broken
    # and textured boundaries. Accommodate a one-pixel offset of the rail.
    delta = vals[:, :, :6] - vals[:, :, 3:]
    return delta


def _duplicates(rows, size, gray):
    """Find repeated glazing proposals from two geometry passes."""
    owners = {a["parent"] for a, _, _ in rows if "parent" in a}
    panes = {}
    for j, (a, q, t) in enumerate(rows):
        if (
            a.get("role") == "window_pane"
            and "parent" in a
            and rows[a["parent"]][0].get("role") == "window"
        ):
            panes.setdefault(a["parent"], []).append(j)
    if not panes:
        return
    scale = np.array(gray.shape[::-1]) / size
    gray = gray.astype("f")
    for j, (a, q, t) in enumerate(rows):
        if a.get("role") or a.get("form") != "panel" or "parent" in a or j in owners:
            continue
        p = (np.asarray(q).reshape(-1, 2) * scale).astype("f")
        if len(p) != 4 or not cv.isContourConvex(p):
            continue
        area = cv.contourArea(p)
        if area < 60:
            continue
        for k, children in panes.items():
            if j < max(children):
                continue
            frame = (np.asarray(rows[k][1]).reshape(-1, 2) * scale).astype("f")
            if (
                not cv.isContourConvex(frame)
                or cv.intersectConvexConvex(p, frame)[0] < 0.85 * area
            ):
                continue
            matched = 0
            covered = 0
            for idx in children:
                pane = (np.asarray(rows[idx][1]).reshape(-1, 2) * scale).astype("f")
                if not cv.isContourConvex(pane):
                    continue
                common = cv.intersectConvexConvex(p, pane)[0]
                if common > 0.60 * cv.contourArea(pane):
                    matched += 1
                    covered += common
            if matched == 0 or covered < 0.58 * area:
                continue
            # Do not expose unrelated foreground estimates which were
            # previously cut off at the measured boundary of the pane.
            conflict = False
            for part, outline, _ in rows[k + 1 : j]:
                if part.get("role") in {
                    None,
                    "wall",
                    "window",
                    "window_pane",
                    "window_mullion",
                    "window_sill",
                    "curtain",
                }:
                    continue
                poly = (np.asarray(outline).reshape(-1, 2) * scale).astype("f")
                if cv.intersectConvexConvex(cv.convexHull(poly), p)[0] > 0:
                    conflict = True
                    break
            if conflict:
                continue
            left, top, w, h = cv.boundingRect(p.astype("i4"))
            context = gray[
                max(0, top - 3) : top + h + 3, max(0, left - 3) : left + w + 3
            ]
            threshold = max(6, 0.09 * np.ptp(context))
            edges = _edges(gray, p)
            strength = np.maximum(
                (edges > threshold).mean(1), (edges < -threshold).mean(1)
            ).max(1)
            yield j, k, matched, covered / area, strength


def refine(rows, size, gray, rgb, *, trace=False):
    """Remove only unowned surface estimates that hide the same measured panes."""
    if min(gray.shape) < 32:
        return rows
    skip = {
        j
        for j, k, count, fraction, edges in _duplicates(rows, size, gray)
        if (edges > 0.70).sum() >= 3
    }
    if not skip:
        return rows
    return reindex(rows, [j for j in range(len(rows)) if j not in skip])
