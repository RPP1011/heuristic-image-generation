"""Check the measured silhouette of independent airframe proposals."""

import cv2 as cv
import numpy as np

from . import branch_detector, proposal_outline


def confirm(gray, rect, evidence):
    x, y, r, b = rect
    if r - x < 18 or r - x < 1.6 * (b - y) or evidence["horizontal_fraction"] < 0.50:
        return None
    shape = proposal_outline.trace(gray, rect)
    if shape is None:
        return None
    q = shape.astype("f")
    area = cv.contourArea(q)
    fill = area / ((r - x) * (b - y))
    hull = cv.contourArea(cv.convexHull(q))
    if not 0.18 <= fill <= 0.54 or area > 0.8 * hull:
        return None
    # Use the earlier aircraft_shape tether test only with a complete
    # observation strip. A truncated view cannot establish a trailing line.
    width = r - x
    depth = int(0.32 * width)
    if b + depth <= len(gray):
        edges = cv.Canny(cv.GaussianBlur(gray, (3, 3), 0.7), 14, 35, L2gradient=True)
        strip = edges[b : b + depth, x:r]
        if (
            np.count_nonzero(strip) > 0.45 * width
            and np.count_nonzero(strip.any(0)) < 0.5 * width
            and np.count_nonzero(strip.any(1)) > 0.7 * depth
        ):
            return None
    return shape


def detect(gray, image=None):
    if min(gray.shape) < 24:
        return []
    rects, x = branch_detector.regions(gray)
    result = []
    for n, j, w in branch_detector.rank(rects, x, ["airplane"], minimum=0.20):
        f = dict(zip(branch_detector.programs()["fields"], x[j]))
        q = confirm(gray, rects[j], f)
        if q is not None:
            result.append(
                (
                    w,
                    [(n, q / gray.shape[::-1])],
                    "profile votes with an elongated concave silhouette",
                    {
                        "region": rects[j].tolist(),
                        "horizontal_fraction": float(f["horizontal_fraction"]),
                    },
                )
            )
    return result
