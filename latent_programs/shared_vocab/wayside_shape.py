"""Recover small stop signs by testing the contour and lettering at source scale."""

import cv2 as cv
import numpy as np

from . import octagon_shape as octagon

RULE = "eight corners and a four-glyph baseline at source scale"


def panels(rgb):
    """Use red contrast only to propose closed boundaries, including off-axis signs."""
    r, g, b = cv.split(rgb)
    z = cv.subtract(r, cv.max(g, b))
    if cv.countNonZero(cv.threshold(z, 24, 255, cv.THRESH_BINARY)[1]) < 60:
        return
    for cut in (24, 55, 95):
        mask = cv.threshold(z, cut, 255, cv.THRESH_BINARY)[1]
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            _, _, w, h = cv.boundingRect(c)
            if min(w, h) < 10 or not 0.39 < w / h < 1.55 or len(c) < 8:
                continue
            hull = cv.convexHull(c)
            a = cv.contourArea(hull) / (w * h)
            if not 0.50 < a < 0.92 or cv.contourArea(c) < 0.28 * w * h:
                continue
            for r in (0.06, 0.03, 0.018, 0.01):
                q = cv.approxPolyDP(hull, r * min(w, h), True)[:, 0]
                if len(q) == 8:
                    break
            if len(q) != 8:
                continue
            j = np.argmin(q[:, 1] + 0.24 * q[:, 0])
            q = np.roll(q, -j, axis=0)
            center = q.mean(0)
            axes = (octagon._CORNERS.T @ q) / (4 * (1 + octagon._A**2))
            err = np.linalg.norm(
                q - center - octagon._CORNERS @ axes, axis=1
            ) / np.mean(np.diag(axes))
            if err.max() < 0.33:
                yield q, center, axes, err.max()


def detect(gray, image=None):
    if image is None or min(image.shape[:2]) < 10:
        return []
    g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    options = []
    for poly, c, a, err in panels(image):
        score = octagon.read_sign(g, c, a)
        if score < 0.47:
            continue
        q = np.clip((c + 0.5 + 1.045 * (poly - c)) / g.shape[::-1], 0, 1)
        options.append(
            (
                float(score),
                [("stop_sign", q)],
                RULE,
                {
                    "glyph_score": round(float(score), 4),
                    "corner_error": round(float(err), 4),
                },
            )
        )
    return sorted(options, key=lambda v: -v[0])
