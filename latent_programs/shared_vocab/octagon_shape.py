"""An affine octagon with four aligned glyphs and a contrasting perimeter."""

import cv2 as cv
import numpy as np

_A = np.sqrt(2) - 1
_CORNERS = np.array(
    [[-_A, -1], [_A, -1], [1, -_A], [1, _A], [_A, 1], [-_A, 1], [-1, _A], [-1, -_A]],
    "f",
)


def outlines(gray):
    """Simplify closed contours, then check all eight corners against one affine fit."""
    smooth = cv.GaussianBlur(gray, (3, 3), 0.65)
    masks = [
        cv.Canny(smooth, 30, 80),
        cv.adaptiveThreshold(
            smooth, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 15, 5
        ),
    ]
    # Broken or doubled rims can defeat hysteresis. Alternate thresholds
    # find the inner boundary where the face meets the narrow rim.
    masks.extend(
        cv.threshold(smooth, level, 255, cv.THRESH_BINARY_INV)[1]
        for level in (45, 60, 100, 145, 180)
    )
    masks.extend(
        cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((5, 5), "u1")) for m in masks[2:]
    )
    for m in masks:
        for c in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            if len(c) < 8:
                continue
            _, _, w, h = cv.boundingRect(c)
            if (
                min(w, h) < 13
                or not 0.52 < w / h < 1.42
                or cv.contourArea(c) < 0.58 * w * h
            ):
                continue
            hull = cv.convexHull(c)
            for r in [0.035, 0.06, 0.025]:
                q = cv.approxPolyDP(hull, r * min(w, h), True)[:, 0]
                if len(q) == 8:
                    break
            if len(q) != 8:
                continue
            j = np.argmin(q[:, 1] + 0.28 * q[:, 0])
            q = np.roll(q, -j, axis=0)
            center = q.mean(0)
            axes = (_CORNERS.T @ q) / (4 * (1 + _A * _A))
            err = np.linalg.norm(q - center - _CORNERS @ axes, axis=1) / np.mean(
                np.diag(axes)
            )
            if err.max() < 0.23:
                # An inscribed octagon can approximate a disk. Its edge
                # midpoints would all sit well inside the real contour.
                midpoints = 0.5 * (q + np.roll(q, 1, axis=0))
                depths = [
                    abs(cv.pointPolygonTest(c, tuple(p), True)) for p in midpoints
                ]
                if np.median(depths) < max(1.25, 0.021 * min(w, h)):
                    yield q, center, axes


def strokes():
    """Construct an S curve, a T bar, an O counter and the bowl and stem of P."""
    glyphs = np.zeros((36, 88), "u1")
    s = [
        [17, 10],
        [15, 5],
        [10, 3],
        [5, 5],
        [3, 10],
        [5, 14],
        [15, 21],
        [17, 25],
        [15, 31],
        [10, 33],
        [5, 31],
        [3, 26],
    ]
    top = [[24, 4], [40, 4]]
    stem = [[32, 4], [32, 33]]
    p = [[69, 33], [69, 4], [78, 4], [83, 7], [83, 15], [78, 19], [69, 19]]
    cv.polylines(glyphs, [np.int32(a) for a in (s, top, stem, p)], False, 255, 4)
    cv.ellipse(glyphs, (54, 18), (7, 15), 0, 0, 360, 255, 4)
    return [
        cv.resize(glyphs, (w, h), interpolation=cv.INTER_AREA)
        for w in (35, 40, 44)
        for h in (14, 18, 21)
    ]


_GLYPHS = strokes()


def read_sign(gray, center, axes):
    best = 0
    # A regular octagon leaves a 45 degree ambiguity in the text baseline.
    for angle in (0, np.pi / 4, -np.pi / 4):
        u, v = np.cos(angle), np.sin(angle)
        basis = np.array([[u, v], [-v, u]]) @ axes
        affine = np.vstack([basis / 24, center - basis.sum(0)]).T
        patch = cv.warpAffine(
            gray,
            affine,
            (48, 48),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REPLICATE,
        )
        mid = patch[12:36, 2:46]
        if mid.std() < 10:
            continue
        for template in _GLYPHS:
            response = cv.matchTemplate(mid, template, cv.TM_CCOEFF_NORMED)
            best = max(best, float(response.max()))
    return best


def propose(gray):
    options = []
    for q, center, axes in outlines(gray):
        score = read_sign(gray, center, axes)
        if score > 0.47:
            options.append((score, q, center))
    keep = []
    for score, q, center in sorted(options, key=lambda x: -x[0]):
        if any(np.linalg.norm(center - p) < 0.4 * np.ptp(q[:, 0]) for p in keep):
            continue
        keep.append(center)
        yield score, [("stop_sign", q + 0.5)]
