"""Resolve competing interpretations of isolated shapes above an open field."""

import cv2 as cv
import numpy as np

from . import formation_shape, tether_shape

FORMATION = "repeated bilateral aircraft with two measured wings"
SAIL = "isolated silhouette over textured ground or alongside other sails"


def detect(gray, image=None):
    """Resolve congruent airframes before accepting the weaker sail hypothesis."""
    field = tether_shape.field_contours(gray)
    if not field:
        return []
    contours, horizon, *_ = field
    source = cv.cvtColor(image, cv.COLOR_RGB2GRAY) if image is not None else gray
    found = []
    occupied = set()
    for box, score, parts, peers in formation_shape.detect(
        gray, source, contours, horizon
    ):
        occupied.add(box)
        found.append((score, parts, FORMATION, {"similar_neighbors": peers}))
    scale = np.array(source.shape[::-1]) / gray.shape[::-1]
    for contour in contours:
        box = cv.boundingRect(contour)
        if box in occupied or min(box[2:]) < 2 or box[1] + box[3] > horizon + 1:
            continue
        if max(box[2:]) > 0.35 * max(gray.shape):
            continue
        if formation_shape.regular_marker(source, scale, box):
            occupied.add(box)
    for score, parts in tether_shape.sails(gray, field, occupied):
        found.append((score, parts, SAIL, {}))
    return found
