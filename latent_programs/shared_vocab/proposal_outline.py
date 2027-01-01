"""Recover a compact contour when a candidate came from closed image edges."""

import cv2 as cv
import numpy as np


def trace(gray, rect):
    """Return a measured polygon, or None for artificial windows and thin strokes."""
    x, y, r, b = map(int, rect)
    if min(x, y) < 0 or r > gray.shape[1] or b > gray.shape[0] or x >= r or y >= b:
        raise ValueError("Expected a nonempty box within the image")
    edges = cv.Canny(cv.GaussianBlur(gray, (3, 3), 0.7), 35, 90)
    best, area = None, 0.12 * (r - x) * (b - y)
    for kernel in (None, (3, 3), (7, 3)):
        closed = (
            edges
            if kernel is None
            else cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones(kernel, np.uint8))
        )
        for contour in cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.boundingRect(contour) != (x, y, r - x, b - y):
                continue
            value = cv.contourArea(contour)
            if value > area:
                best, area = contour, value
    if best is None:
        return None
    # Discard excursions along isolated open strokes. A narrow branch traced
    # twice can produce a self-intersecting contour after simplification.
    tolerance = 0.6
    while True:
        poly = cv.approxPolyDP(best, tolerance, True).reshape(-1, 2)
        if len(poly) <= 12:
            break
        tolerance *= 1.18
    if (
        len(poly) < 3
        or cv.contourArea(poly) < 0.7 * area
        or len(np.unique(poly, axis=0)) != len(poly)
    ):
        return None
    return poly.astype(float) + 0.5
