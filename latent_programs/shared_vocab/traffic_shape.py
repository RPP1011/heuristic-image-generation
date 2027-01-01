"""Vertical traffic lamps identified from a housing and three aligned lenses.

Both inactive lenses must repeat the same pattern of reflections. Contrast
along the radius of each lens distinguishes arcs from vertical slats.
"""

import cv2 as cv
import numpy as np


def housings(g):
    """Find a dark rectangular frame and normalize its face to 24 by 60 pixels."""
    for v in (45, 85, 125, 165):
        mask = cv.threshold(g, v, 255, cv.THRESH_BINARY_INV)[1]
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), "u1"))
        for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(c)
            if (
                min(w, h) < 5
                or h < 14
                or not 0.23 < w / h < 0.68
                or cv.contourArea(c) < 0.53 * w * h
            ):
                continue
            if x < 2 or x + w + 1 >= g.shape[1] or y < 2 or y + h + 1 >= len(g):
                continue
            rect = cv.minAreaRect(c)
            if abs((rect[2] + 45) % 90 - 45) > 20:
                continue
            q = cv.boxPoints(rect)
            j = np.argmin(q[:, 1] + q[:, 0])
            q = np.roll(q, -j, axis=0)
            if q[1, 0] < q[-1, 0]:
                q = q[[0, 3, 2, 1]]
            w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
            if not 0.25 < w / h < 0.58:
                continue
            a = (q[1] - q[0]) / 24
            b = (q[3] - q[0]) / 60
            M = np.stack([a, b, q[0] - a * 8 - b * 6]).T
            p = cv.warpAffine(
                g,
                M,
                (40, 72),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REPLICATE,
            ).astype("f")
            contrasts = (
                p[10:62, 3] - p[10:62, 12],
                p[10:62, 37] - p[10:62, 28],
                p[2, 10:30] - p[9, 10:30],
                p[-3, 10:30] - p[-10, 10:30],
            )
            votes = np.array([(d > 12).mean() for d in contrasts])
            if votes.min() >= 0.60 and votes.mean() >= 0.85:
                yield q, p


def lens_stack(p):
    """Fit one common vertical spacing to two unlit lenses and an active one."""
    y, x = np.mgrid[-8:9, -8:9]
    r = np.hypot(x, y)
    gy, gx = np.where(r < 8.5)
    t, k, a = np.meshgrid([14, 16, 18], [17, 19, 21, 23], [18, 20, 22])
    centers = t.reshape(-1, 1) + np.arange(3) * k.reshape(-1, 1)
    yy = np.clip(centers[:, :, None] + gy - 8, 0, len(p) - 1)
    xx = a.reshape(-1, 1, 1) + gx - 8
    canvas = p[yy, xx]
    rr = r[gy, gx]
    outer = canvas[:, :, rr > 6.8]
    inner = canvas[:, :, rr < 4.5]
    delta = inner.mean(2) - outer.mean(2)
    idx = np.argmax(delta, axis=1)
    i = (np.arange(len(delta)), idx)
    bright = (inner[i].mean(-1)[:, None] - outer[i] > 13).mean(-1)
    good = (
        (delta[i] > 22)
        & (np.partition(delta, 1, axis=1)[:, 1] < 0.5 * delta[i])
        & (bright > 0.8)
    )
    if not good.any():
        return None
    # Correlation of the two inactive lenses at each candidate position.
    pts = canvas - canvas.mean(-1, keepdims=True)
    norm = pts / np.sqrt((pts**2).mean(-1, keepdims=True) + 8)
    corr = (np.roll(norm, 1, axis=1) * np.roll(norm, -1, axis=1)).mean(-1)[i]
    good &= corr > 0.45
    if not good.any():
        return None
    # Score only annuli around the fitted centers. Allow a symbol or arrow
    # inside the active lens while requiring two visible arcs elsewhere.
    ring = rr >= 3
    ax = (gx[ring] - 8) / rr[ring]
    ay = (gy[ring] - 8) / rr[ring]
    dx = cv.Sobel(p, cv.CV_32F, 1, 0)[yy, xx][:, :, ring] / 8
    dy = cv.Sobel(p, cv.CV_32F, 0, 1)[yy, xx][:, :, ring] / 8
    magnitude = np.hypot(dx, dy).mean(-1)
    radial = abs(ax * dx + ay * dy)
    tangential = abs(ax * dy - ay * dx)
    alignment = (radial - tangential).mean(-1) / (magnitude + 0.01)
    # Each arc must turn in both axes. A straight edge can have a large
    # radial projection on one side of a sampled ring.
    horizontal = abs(dx).mean(-1)
    vertical = abs(dy).mean(-1)
    good &= (
        np.minimum(horizontal, vertical) > 0.36 * np.maximum(horizontal, vertical)
    ).all(1)
    good &= magnitude.min(1) > 4
    good &= alignment[i] > 0.08
    good &= np.minimum(np.roll(alignment, 1, 1)[i], np.roll(alignment, -1, 1)[i]) > 0.28
    if not good.any():
        return None
    scores = np.where(good, (corr + bright + alignment.mean(1)) / 3, 0)
    winner = scores.argmax()
    return float(scores[winner]), centers[winner]


def propose(gray):
    options = []
    for q, p in housings(gray):
        match = lens_stack(p)
        if match is None:
            continue
        score, centers = match
        # A bright outer lamp can break the threshold contour. Include its
        # measured ring even when the housing alone would clip the lens.
        axis = (q[3] - q[0]) / 60
        q[:2] += min(0, centers[0] - 8 - 6) * axis
        q[2:] += max(0, centers[2] + 8 - 66) * axis
        options.append((score, q))
    kept = []
    for score, q in sorted(options, key=lambda x: -x[0]):
        if any(
            np.linalg.norm(q.mean(0) - center) < 0.35 * np.ptp(q[:, 1])
            for center in kept
        ):
            continue
        kept.append(q.mean(0))
        yield score, [("traffic_light", np.clip(q + 0.5, 0, gray.shape[1::-1]))]
