"""Recover exposed wall strips and openings beside indoor objects.

An upright border must persist in the image. On the wall side, follow
the low-detail surface until foreground texture interrupts it. A second,
opposing border can support a window even when furniture hides its sill.
All additions go behind existing pieces and retain their parent links.
"""

import cv2 as cv
import numpy as np

ROLES = {"window", "window_blinds", "bed", "bookcase", "picture_frame", "tv", "laptop"}


def _edges(g):
    """Measure a left-side wall or jamb. Mirror for the right side."""
    h, w = g.shape
    seg = cv.createLineSegmentDetector().detect(g)[0]
    if seg is None:
        return
    field = cv.GaussianBlur(g, (3, 3), 0.7)
    detail = cv.dilate(field, None) - cv.erode(field, None)
    for x, y, u, v in seg.reshape(-1, 4):
        if y > v:
            x, y, u, v = u, v, x, y
        if y > 0.09 * h or v - y < 0.15 * h or abs(x - u) > 0.2 * (v - y):
            continue
        slope = (u - x) / (v - y)
        left = x - y * slope
        if not 0.115 * w <= left <= 0.47 * w:
            continue
        Y = np.arange(int(h * 0.88))
        edge = left + slope * Y
        if min(edge) < 9 or max(edge) > w - 7:
            continue
        mid = Y < 0.9 * v
        X = np.rint(edge[:, None] + np.arange(-5, 6)).astype(int)
        across = field[Y[:, None], np.clip(X, 0, w - 1)]
        diff = across[:, 1:4].mean(1) - across[:, 7:10].mean(1)
        polarity = np.sign(np.median(diff[mid]))
        support = (diff[mid] * polarity > 6).mean()
        contrast = abs(np.median(diff[mid]))
        patch = np.arange(w) < edge[:, None] - 3
        flat = ((detail[: len(Y)] < 12) & patch).sum(1) / patch.sum(1)
        visible = flat[mid].mean()
        inside = detail[
            Y[:, None], np.clip(X[:, 0, None] + np.arange(10, 25), 0, w - 1)
        ]
        texture = (inside[mid] > 13).mean()
        busy = np.convolve((flat < 0.57).astype(float), np.ones(5), "same")
        broken = np.flatnonzero((busy >= 3) & (Y > 0.7 * v))
        stop = min(round(h * 0.75), int(broken[0]) if len(broken) else int(0.8 * h))
        below = (detail[stop : stop + 12, : int(edge[stop])] > 15).mean()
        further = (diff[:stop] * polarity > 5).mean()
        yield np.array(
            [left, slope, v, stop, support, contrast, visible, texture, below, further]
        )


def _proposals(rows, size, g):
    h, w = g.shape
    if min(g.shape) < 50:
        return
    roles = {a.get("role") for a, q, _ in rows}
    if not ROLES.intersection(roles):
        return
    occupied = np.zeros_like(g)
    for a, q, _ in rows:
        cv.fillPoly(occupied, [np.rint(np.asarray(q) * [w, h] / size).astype("i4")], 1)
    sides = [list(_edges(a)) for a in (g, cv.flip(g, 1))]
    for inv, lines in enumerate(sides):
        best = None
        for x, t, v, s, k, c, f, m, u, support in lines:
            if (
                v < 0.2 * h
                or s < 0.23 * h
                or k < 0.8
                or c < 12
                or f < 0.81
                or support < 0.73
                or u < 0.16
            ):
                continue
            q = np.array([[0, 0], [x, 0], [x + t * s, s], [0, s]])
            if inv:
                q[:, 0] = w - q[:, 0]
            field = cv.fillPoly(np.zeros_like(g), [np.rint(q).astype("i4")], 1) > 0
            if occupied[field].mean() > 0.18:
                continue
            if np.mean((g[field] > 244) | (g[field] < 9)) > 0.18:
                continue
            score = k + f + support + min(0.4, v / h) + m * 0.3
            if best is None or score > best[0]:
                best = score, q
        if best:
            yield (
                "wall",
                best[1],
                "open wall surface bounded by an upright and clutter below",
            )
    if "window" not in roles:
        opening = max(_openings(*sides, g), key=lambda item: item[0], default=None)
        if opening:
            yield "window", opening[1], "bright opening between two upright jambs"


def _openings(left, right, g):
    """Verify extended parallel borders and contrast with both outer surfaces."""
    h, w = g.shape
    for x, t, v, _, k, _, f, *_ in left:
        if v < 0.31 * h or k < 0.8 or f < 0.55:
            continue
        for a, d, r, _, l, _, b, *_ in right:
            span = w - a - x
            if not 0.23 * w < span < 0.69 * w or r < 0.31 * h or l < 0.8 or b < 0.55:
                continue
            if abs(t + d) > 0.2:
                continue
            y = int(min(r, v) * 0.55)
            clear = g[:y, int(x + 0.2 * span) : int(w - a - 0.2 * span)]
            outer = max(
                np.median(g[:y, : int(x - 4)]), np.median(g[:y, int(w - a + 4) :])
            )
            contrast = np.median(clear) - outer
            if contrast < 42 or np.median(clear) < 162:
                continue
            height = (r + v) / 2
            if w - a - d * height - x - t * height < span * 0.6:
                continue
            yield (
                contrast * height,
                np.array(
                    [
                        [x, 0],
                        [w - a, 0],
                        [w - a - d * height, height],
                        [x + t * height, height],
                    ]
                ),
            )


def refine(rows, size, gray, image=None, *, trace=False):
    """Insert supported surfaces behind prior claims, within the piece budget."""
    from .object_shapes import FORMS, reindex

    if not rows or len(rows) >= 96:
        return rows
    combined = rows.copy()
    for role, q, rule in _proposals(rows, size, gray):
        if len(combined) >= 96:
            break
        part = {"form": FORMS[role], "role": role}
        poly = np.clip(q / gray.shape[::-1], 0, 1) * size
        info = (
            {
                "method": "upright edge and room context",
                "rule": rule,
                "uncertain": True,
                "inferred_role": role,
            }
            if trace
            else rule
        )
        combined.append((part, poly, info))
    if len(combined) == len(rows):
        return rows
    return reindex(
        combined, list(range(len(rows), len(combined))) + list(range(len(rows)))
    )
