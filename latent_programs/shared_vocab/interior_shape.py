"""Trace an exposed upper wall around an upright picture, screen or opening.

A wall is a backing plane, so its outline extends *behind* the inset. This
rule never assigns a name to the inset. It looks for a supported frame with
room on both sides, independently of the existing wall-corner rule.
"""

from itertools import pairwise

import cv2 as cv
import numpy as np

from . import corner_shape
from .window_shape import grid


def _frames(gray):
    """Use supported rails for larger frames and closed edges for small ones."""
    yield from grid(gray)
    h, w = gray.shape
    field = cv.GaussianBlur(gray, (3, 3), 0.7)[: round(0.72 * h)]
    for low in (20, 60):
        edges = cv.Canny(field, low, low * 2)
        for contour in cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, width, height = cv.boundingRect(contour)
            if (
                min(width, height) < 13
                or not 0.16 * w <= width <= 0.52 * w
                or min(x, w - x - width) < 10
                or y > 0.26 * h
                or cv.contourArea(contour) < 0.8 * width * height
            ):
                continue
            q = cv.approxPolyDP(contour, 0.045 * cv.arcLength(contour, True), True)
            if len(q) != 4 or not cv.isContourConvex(q):
                continue
            # Order top-left, top-right, bottom-right, bottom-left like grid().
            q = q[:, 0]
            right, bottom = (q > q.mean(0)).T
            order = (right ^ bottom) + 2 * bottom
            if len(set(order)) == 4:
                yield q[np.argsort(order)]


def _anchors(gray, flat):
    h, w = gray.shape
    for q in _frames(gray):
        x, y, r, b = np.rint([*q.min(0), *q.max(0)]).astype(int)
        width, height = r - x, b - y
        if (
            min(x, w - r) < 11
            or y > 0.26 * h
            or not 0.18 * h < b < 0.68 * h
            or not max(0.16 * w, 0.6 * height) <= width <= 0.5 * w
            or max(abs(q[0, 0] - q[3, 0]), abs(q[1, 0] - q[2, 0])) > 0.12 * height
            or max(abs(q[0, 1] - q[1, 1]), abs(q[3, 1] - q[2, 1])) > 0.12 * width
        ):
            continue
        # The upper rail may reach the image boundary. Otherwise the wall
        # must also be exposed above it. Do not measure on the frame itself.
        if y > 5 and flat[: y - 4, x:r].mean() < 0.63:
            continue
        left = flat[y:b, max(0, x - 22) : x - 4].mean()
        right = flat[y:b, r + 4 : r + 22].mean()
        if min(left, right) < 0.60 or max(left, right) < 0.80:
            continue
        detail = 1 - flat[y + 3 : b - 3, x + 3 : r - 3].mean()
        # A low-detail opening needs stronger surrounding surface evidence.
        if detail < 0.34 or detail + (left + right) / 2 < 1.25:
            continue
        # Prefer a complete frame over a smaller internal pane.
        support = (left + right + detail + flat[:b].mean()) / 4
        yield float((support + 0.24 * b / h) / 1.24), x, r, b


def _extent(side):
    """Stop at the first sustained vertical break outside the rim."""
    busy = (side > 10).mean(0)
    abutting = (busy[1:] + busy[:-1]) / 2
    breaks = np.flatnonzero(abutting[8:] > 0.4)
    return 9 + breaks[0] if len(breaks) else side.shape[1]


def _wall(spread, x, r, b):
    h, w = spread.shape
    left = x - _extent(spread[: b - 3, :x][:, ::-1])
    right = r + _extent(spread[: b - 3, r:])
    # Require at least as much exposed width as framed width. Tight
    # enclosures (e.g. a microwave in cabinetry) are ambiguous.
    if right - left < max(0.5 * w, 2 * (r - x)):
        return None
    # Trace the top of foreground clutter across the plane. In the absence
    # of a boundary, limit the unsupported extension below the frame.
    cuts = np.rint(np.linspace(left, right, 8)).astype(int)
    stop = min(round(0.75 * h), round(b + 0.24 * h))
    base = []
    for a, z in pairwise(cuts):
        mid = (a + z) / 2
        # Ignore the frame itself even if only part of a strip crosses it.
        start = int(b + 4 if a < r and z > x else 0.88 * b)
        busy = (spread[start:stop, a:z] > 8).mean(1)
        edge = np.flatnonzero(busy > 0.45)
        base.append([mid, start + edge[0] if len(edge) else stop])
    return np.array(
        [[left, 0], [right, 0], [right, base[-1][1]], *base[::-1], [left, base[0][1]]],
        float,
    )


def propose(gray):
    """Yield a wall around the strongest supported inset on the upper plane."""
    if min(gray.shape) < 48:
        return
    smooth = cv.GaussianBlur(gray, (3, 3), 0.75)
    spread = cv.dilate(smooth, None) - cv.erode(smooth, None)
    flat = spread < 12
    if flat[: round(0.4 * len(gray))].mean() < 0.42:
        return
    anchor = max(_anchors(gray, flat), default=None)
    if anchor is not None:
        score, x, r, b = anchor
        outline = _wall(spread, x, r, b)
        if outline is not None:
            yield score, [("wall", outline)]


def combined(gray):
    """Preserve the earlier corner evidence ahead of the inset proposals."""
    yield from corner_shape.propose(gray)
    yield from propose(gray)
