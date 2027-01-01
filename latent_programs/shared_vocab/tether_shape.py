"""Isolated sail shapes on a broad, smooth field above a textured horizon.

Work in the ordinary 160-pixel frame. Each proposed kite has a separate
contour. The flight context supports a weak sail but never adds unobserved
neighbors. Birds and aircraft on the same background can still pass.
"""

import cv2 as cv
import numpy as np


def _open_field(gray):
    h, w = gray.shape
    if min(w, h) < 40:
        return None
    # A wide band of texture is a stronger skyline cue than the first edge,
    # which is often the object itself, its line or a thin cloud.
    rough = (cv.dilate(gray, None) - cv.erode(gray, None)) > 11
    if rough[: h // 4].mean() > 0.2:
        return None
    clear = cv.blur(rough.astype("f"), (3, 3)) < 0.4
    bands = np.convolve(clear.mean(1), np.full(4, 0.25), mode="valid")
    breaks = np.flatnonzero(bands < 0.64)
    horizon = int(breaks[0] + 2) if len(breaks) else h
    if horizon < h / 3 or rough[:horizon].mean() > 0.13:
        return None
    field = gray[:horizon]
    levels = np.median(field, axis=1)
    # Reject lateral partitions and points of light on a black background.
    if np.abs(field - levels[:, None]).mean() > 22 or (levels < 30).mean() > 0.35:
        return None
    return horizon, horizon < h and rough[horizon:].mean() > 0.38


def _simple(poly):
    """Untangle shortcut edges that crossed when a thin tail was simplified."""
    for _ in range(len(poly)):
        sides = np.roll(poly, -1, axis=0) - poly
        d = poly[None] - poly[:, None]
        cross = sides[:, 0, None] * d[:, :, 1] - sides[:, 1, None] * d[:, :, 0]
        opposite = cross * np.roll(cross, -1, axis=1) < 0
        i, j = np.where(np.triu(opposite & opposite.T))
        if not len(i):
            # If a tip pinches against a nonadjacent side, the small patch
            # has no resolvable notch there.
            between = (d * (d - sides[:, None])).sum(2) < 0
            if np.any((cross == 0) & between):
                return cv.convexHull(poly)[:, 0]
            return poly
        a, b = int(i[0]) + 1, int(j[0]) + 1
        poly[a:b] = poly[a:b][::-1]
    return cv.convexHull(poly)[:, 0]


def _many_tips(poly):
    """A star of projecting tips can indicate fuselage, tail and two wings."""
    v = poly - np.roll(poly, 1, axis=0)
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    cosine = (unit * np.roll(unit, -1, axis=0)).sum(1)
    turn = v[:, 0] * np.roll(v[:, 1], -1) - v[:, 1] * np.roll(v[:, 0], -1)
    convex = turn * cv.contourArea(poly, oriented=True) > 0
    return np.count_nonzero((cosine < -0.35) & convex) >= 5


def _outline(contour, width, height):
    tolerance = max(0.5, 0.045 * max(width, height))
    while True:
        poly = cv.approxPolyDP(contour, tolerance, True)[:, 0]
        if len(poly) <= 12:
            break
        tolerance *= 1.14
    if len(poly) < 3 or cv.contourArea(poly) < 1:
        return None
    # A one-pixel spur can trace the same neck twice. Only approximate
    # these ambiguous contours when the whole object is small.
    unique = np.unique(poly, axis=0, return_counts=True)[1]
    if unique.max() > 1:
        if max(width, height) > 14:
            return None
        poly = cv.convexHull(poly)[:, 0]
    poly = _simple(poly)
    if _many_tips(poly):
        return None
    # Contours trace centers of boundary pixels. Move partway toward their
    # outer edges while retaining the measured aspect and concavity.
    center = poly.mean(0)
    return center + (poly - center) * (1 + 0.55 / np.array([width - 1, height - 1]))


def _sail(contour, horizon, residual, active):
    h, w = active.shape
    x, y, width, height = cv.boundingRect(contour)
    if min(x, y, w - x - width, h - y - height) <= 0:
        return None
    if y + height > horizon + 1 or y + 0.5 * height > 2 * h / 3:
        return None
    major = max(width, height)
    if min(width, height) < 2 or major < 3 or major > 0.35 * max(w, h):
        return None
    if width > 2.3 * height or height > 3.7 * width:
        return None
    if height > 8 and height > 2.5 * width:
        return None
    # Require a filled patch. A very wide pair of open wings and a wire
    # with no sail both have too little support across the span.
    area = cv.contourArea(contour)
    box = (width - 1) * (height - 1)
    if area < 1 or area < 0.13 * box:
        return None
    if width > 12 and width > 1.6 * height and area < 0.43 * box:
        return None
    if major > 9 and area < 0.30 * cv.contourArea(cv.convexHull(contour)):
        return None
    # Require open space all around the candidate, even near the skyline.
    region = active[y : y + height, x : x + width]
    view = active[max(y - 4, 0) : y + height + 4, max(x - 4, 0) : x + width + 4]
    if view.sum() - region.sum() > 0.21 * (view.size - region.size):
        return None
    strength = int(residual[y : y + height, x : x + width].max())
    if strength < 38:
        return None
    poly = _outline(contour, width, height)
    if poly is None:
        return None
    return strength, (poly + 0.5) / [w, h]


def field_contours(gray):
    """Locate isolated contours once for both airborne hypotheses."""
    field = _open_field(gray)
    if field is None:
        return
    horizon, ground = field
    # Local median removes the sky gradient without a color assumption.
    # Require fine edge detail where the broader contrast is weak.
    residual = cv.absdiff(gray, cv.medianBlur(gray, 17))
    noise = np.median(residual[:horizon])
    if noise > 4:
        return
    grain = cv.absdiff(gray, cv.GaussianBlur(gray, (7, 7), 1.3))
    active = (((residual > max(8, 4 * noise)) & (grain > 2)) | (residual > 16)).astype(
        "u1"
    )
    if active[:horizon].mean() > 0.12:
        return
    contours, _ = cv.findContours(active, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return contours, horizon, ground, residual, active


def sails(gray, field, occupied=()):
    contours, horizon, ground, residual, active = field
    sails = []
    for contour in contours:
        if cv.boundingRect(contour) in occupied:
            continue
        value = _sail(contour, horizon, residual, active)
        if value is not None:
            sails.append(value)
    # Without a visible horizon require repeated, different-sized sails.
    # This rejects lone aircraft and tight formations in an empty field.
    if not ground:
        if len(sails) < 3:
            return
        areas = [cv.contourArea(p.astype("f")) for _, p in sails]
        if max(areas) < 2.5 * min(areas):
            return
    for strength, poly in sorted(sails, key=lambda row: -row[0]):
        if len(sails) == 1 and (
            strength < 65 or max(np.ptp(poly * gray.shape[::-1], axis=0)) < 3
        ):
            continue
        yield strength / 255, [("kite", poly)]


def propose(gray):
    """Standalone sail hypotheses before aircraft competition."""
    field = field_contours(gray)
    if field:
        yield from sails(gray, field)
