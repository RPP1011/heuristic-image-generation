"""Small, isolated sports balls with a well resolved rim and a lit hemisphere."""

import cv2 as cv
import numpy as np

RULE = "Closed bright disc with a circular rim, shaded underside and isolated yellow-green surface"
_ANGLES = np.arange(24) * np.pi / 12
_RAYS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)
_RADII = np.arange(1, 31)[:, None, None] * 0.1


def _profile(image, center, radius):
    points = center + radius * _RADII * _RAYS
    ring = cv.remap(
        image,
        points.astype("f4"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    g = cv.cvtColor(ring, cv.COLOR_RGB2GRAY).astype(float)
    # Each spoke should cross an abrupt silhouette at about the same radius.
    drop = g[:7].mean(axis=0) - g[12:17].mean(axis=0)
    if np.mean(drop > 35) < 0.95 or drop.mean() < 70:
        return
    slope = (g[:-2] - g[2:])[4:15]
    peak = slope.max(axis=0)
    boundary = (slope.argmax(axis=0) + 6) * 0.1
    # First harmonic is the center offset introduced by a shaded rim.
    # Subtract it before testing roundness. This distinguishes an off-center
    # proposal from a centered logo with corners or irregular margins.
    offset = _RAYS.T @ boundary / 12
    scatter = (boundary - _RAYS @ offset).std()
    if peak.mean() < 55 or scatter > 0.135 or np.linalg.norm(offset) > 0.42:
        return
    # A smooth change of illumination across a sphere distinguishes it from
    # a printed dot or a flat lamp. Reject textured or broken interiors.
    normal = _RAYS.T @ g[:7].mean(axis=0) / 12
    fitted = g[:7].mean() + (_RAYS @ normal) * (_RADII[:7, :, 0] / 0.4)
    residual = (g[:7] - fitted).std()
    if normal[1] > -4 or normal[1] > -0.75 * abs(normal[0]) or residual > 16:
        return
    # Fluorescence only supports identification after all shape tests pass.
    hue, sat, _ = cv.split(cv.cvtColor(ring, cv.COLOR_RGB2HSV))
    felt = sat * ((hue >= 28) & (hue <= 49))
    if (
        not 30 < hue[:7].mean() < 44
        or felt[:7].mean() < 94
        or felt[:7].mean() - felt[14:].mean() < 70
    ):
        return
    strength = peak.mean() / (1 + boundary.std())
    return float(strength), offset, boundary.mean(), scatter


def detect(gray, image=None):
    """Fit each small ball on native pixels and return editable normalized outlines."""
    if image is None or min(gray.shape) < 24:
        return []
    h, w = image.shape[:2]
    luminance = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    bright = cv.threshold(luminance, 146, 255, cv.THRESH_BINARY)[1]
    _, _, stats, centers = cv.connectedComponentsWithStats(bright)
    _, _, width, height, area = stats.T
    half = max(w, h) * 0.04
    valid = (
        (area >= 28)
        & (area < np.pi * half**2)
        & (np.minimum(width, height) > 0.66 * np.maximum(width, height))
        & (area > 0.61 * width * height)
        & (area < 0.92 * width * height)
    )
    seeds = centers[valid]
    if not len(seeds):
        return []
    # Cheap prefilter on the center sample, never used to segment the shape.
    x, y = np.rint(seeds).astype(int).T
    colors = image[y, x][None, :, :]
    mask = (
        cv.inRange(
            cv.cvtColor(colors, cv.COLOR_RGB2HSV), (26, 65, 156), (54, 255, 255)
        )[0]
        > 0
    )
    found = []
    for center, n in zip(seeds[mask], area[valid][mask]):
        radius = np.sqrt(n / np.pi)
        if np.any(center < 1.4 * radius) or np.any(center + 1.4 * radius >= [w, h]):
            continue
        fit = _profile(image, center, radius)
        if fit is None:
            continue
        score, offset, extent, scatter = fit
        # Use the fitted rim when its displacement exceeds sampling noise.
        if radius * np.linalg.norm(offset) > 0.5:
            center = center + radius * offset
            radius = radius * extent
        outline = np.clip((center + 0.5 + radius * _RAYS[::2]) / [w, h], 0, 1)
        found.append(
            (
                score,
                [("sports_ball", outline)],
                RULE,
                {"rim_scatter": round(float(scatter), 4)},
            )
        )
    return found
