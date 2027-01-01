"""Trace individual fruit by persistence of paired bowed edges in RGB images.

Closely spaced lobes at different depths can have indistinguishable luminance.
A broad peel-color cue supplies alternate boundaries to test. Geometry and
agreement across levels are mandatory even for a single isolated fruit.
"""

import cv2 as cv
import numpy as np

_X = np.linspace(-1, 1, 9)
_BASIS = np.column_stack((_X**2, _X, np.ones_like(_X)))
_FIT = np.linalg.pinv(_BASIS)
RULE = "paired_bowed_peel_edges"


def _profiles(gray, image):
    r, g, b = cv.split(cv.GaussianBlur(image, (3, 3), 0.72))
    chroma = cv.subtract(cv.min(r, g), b)
    if chroma.max() < 70:
        return
    salience = cv.addWeighted(chroma, 0.55, gray, 0.45, 0)
    peel = cv.inRange(
        cv.cvtColor(image, cv.COLOR_RGB2HSV), (15, 54, 60), (44, 255, 255)
    )
    salience[peel == 0] = 0
    for level in range(45, 235, 12):
        mask = cv.morphologyEx(
            cv.compare(salience, level, cv.CMP_GT), cv.MORPH_OPEN, None
        )
        for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
            n = len(contour)
            if n < 65:
                continue
            area = cv.contourArea(contour)
            if not 0.013 * n * n < area < 0.064 * n * n:
                continue
            center, (w, h), angle = cv.minAreaRect(contour)
            length = max(w, h)
            if length < 32 or length < 0.36 * n or min(w, h) > 0.7 * length:
                continue
            a = np.radians(angle if w > h else angle + 90)
            co, si = np.cos(a), np.sin(a)
            axis = np.array([[co, -si], [si, co]])
            uv = (contour[:, 0] - center) @ axis / length
            bins = np.clip(((uv[:, 0] + 0.5) * 9).astype(int), 0, 8)
            lo = np.full(9, np.inf)
            hi = -lo
            np.minimum.at(lo, bins, uv[:, 1])
            np.maximum.at(hi, bins, uv[:, 1])
            widths = hi - lo
            width = widths[1:-1].mean()
            if widths.min() <= 0 or not 0.14 < width < 0.35:
                continue
            mid = 0.5 * (hi + lo)
            walls = np.stack([lo, hi], 1) * np.sign(_FIT[0] @ mid)
            coeff = _FIT @ walls
            inner, outer = sorted(coeff[0])
            taper = widths[[0, -1]].mean() / width
            if not 0.03 < inner <= outer < 0.34 or taper > 1.18:
                continue
            # Cross sections come from both flanks. Line segments, triangles
            # and noisy clusters do not give two smooth, roughly parallel arcs.
            error = np.sqrt(np.mean((_BASIS @ coeff - walls) ** 2))
            spread = widths[1:-1].std() / width
            samples = np.stack([0.45 * _X, mid], 1) * length @ axis.T + center
            x, y = (
                np.rint(np.clip(samples, 0, np.array(gray.shape[::-1]) - 1))
                .astype(int)
                .T
            )
            tone = gray[y, x]
            color = chroma[y, x].mean()
            if color < 53 or tone.mean() < 88:
                continue
            fit = (
                1
                - 5 * error
                - 0.47 * spread
                - 0.2 * abs(taper - 0.76)
                - tone.std() / 225
                + min(inner, 0.11)
            )
            if fit <= 0.57:
                continue
            strong = (
                fit > 0.70
                and length >= 40
                and inner > max(0.045, 0.53 * outer)
                and area / length**2 > max(0.133, 0.7 * width)
                and color >= 70
                and spread < 0.20
                and error < 0.026
            )
            yield length, np.asarray(center), level, contour, float(fit), strong


def detect(gray, image=None):
    """Recover one editable polygon for each distinct stable arc."""
    if image is None or image.shape[:2] != gray.shape:
        return []
    profiles = sorted(_profiles(gray, image), key=lambda row: -row[0])
    found = []
    accepted = []
    for length, center, _, contour, fit, strong in profiles:
        if not strong or any(
            np.linalg.norm(c - center) < 0.38 * size for size, c in accepted
        ):
            continue
        levels = {
            level
            for size, c, level, *_ in profiles
            if abs(size / length - 1) < 0.18
            and np.linalg.norm(c - center) < 0.13 * length
        }
        if len(levels) < 3:
            continue
        # A truncated crescent could be part of a larger unrelated shape.
        if np.any(contour <= 0) or np.any(contour >= np.array(gray.shape[::-1]) - 1):
            continue
        tolerance = 0.65
        while len(q := cv.approxPolyDP(contour, tolerance, True)) > 12:
            tolerance *= 1.25
        if len(q) < 5:
            continue
        outline = (q[:, 0] + 0.5) / gray.shape[::-1]
        found.append((fit, [("banana", outline)], RULE, {"arc_levels": len(levels)}))
        accepted.append((length, center))
    return found
