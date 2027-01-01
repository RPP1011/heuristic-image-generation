"""Estimate an animal's visible torso from a known face in an unpadded gray frame.

The supplied anchor is near the eyes. Its scale is about 1.3 times head width.
An ensemble of attached ellipses votes on direction and radial extent. Local
boundary measurements then adjust the outline. No source samples are stored
in the polygon, and all texture comparisons are within the same photograph.
"""

from functools import lru_cache

import cv2 as cv
import numpy as np


def appearance(gray, x, y, w):
    """Compare local mean and texture inside the head to the rest of this image."""
    yy, xx = np.indices(gray.shape)
    offset = np.hypot(xx - x, yy - y)
    sigma = max(1, w * 0.045)
    mean = cv.GaussianBlur(gray, (0, 0), sigma)
    deviation = np.sqrt(
        np.maximum(0, cv.GaussianBlur(gray**2, (0, 0), sigma) - mean**2)
    )
    tone = np.clip(mean / 11, 0, 23).astype(int)
    texture = np.clip(np.log1p(deviation) * 2.5, 0, 11).astype(int)

    def histogram(mask):
        bins = np.bincount(tone[mask] * 12 + texture[mask], minlength=24 * 12)
        counts = bins.reshape(24, 12).astype("f")
        return cv.GaussianBlur(counts / (mask.sum() + 1), (7, 7), 1.5)

    face = histogram(offset < 0.32 * w)
    scene = histogram(offset > 0.70 * w)
    contrast = (face - scene) / (face + scene + 0.002)
    return contrast[tone, texture].astype("f")


@lru_cache(maxsize=1)
def silhouettes():
    """Dimensionless body templates at 15-degree intervals around the head."""
    angle, length, width, offset = np.meshgrid(
        np.arange(24) * np.pi / 12,
        [0.62, 0.83, 1.04, 1.25],
        [0.35, 0.48, 0.63, 0.78, 1.02],
        [0.63, 0.93],
    )
    ok = (width <= length * 1.8) & (length <= width * 2.65)
    angle, length, width, offset = [z[ok, None] for z in (angle, length, width, offset)]
    c, s = np.cos(angle), np.sin(angle)
    t = np.arange(32) * np.pi / 16
    dx = length * (offset + np.cos(t))
    dy = width * np.sin(t)
    # The normal to an ellipse differs from its radial direction.
    nx = np.cos(t) / length
    ny = np.sin(t) / width
    norm = np.hypot(nx, ny)
    positions = (c * dx - s * dy, s * dx + c * dy)
    normals = ((c * nx - s * ny) / norm, (s * nx + c * ny) / norm)
    # Intersect 48 rays from the face with each ellipse. The anchor is
    # inside by construction, so each ray has one outward intersection.
    t = np.arange(48) * np.pi / 24 - angle
    a = np.cos(t) / length
    b = np.sin(t) / width
    den = a * a + b * b
    distance = (
        a * offset + np.sqrt((a * offset) ** 2 + den * (1 - offset * offset))
    ) / den
    values = (*positions, *normals, length[:, 0], width[:, 0], angle[:, 0], distance)
    return tuple(z.astype("f") for z in values)


def refine(image, x, y, w, radius, theta):
    """Adjust rays toward nearby edges that continue through adjacent angles."""
    radius = radius.clip(0.35, None)
    i, j = np.cos(theta), np.sin(theta)
    shift = np.linspace(-0.32, 0.38, 29)[:, None]
    r = radius + shift

    def sample(delta):
        return cv.remap(
            image,
            (x + w * (r + delta) * i).astype("f"),
            (y + w * (r + delta) * j).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    outer_a, inner_a, inner_b, outer_b = [
        sample(z) for z in [-0.13, -0.046, 0.046, 0.13]
    ]
    close = np.clip((inner_b - inner_a) / 30, -1, 1)
    wide = np.clip((outer_b - outer_a) / 60, -1, 1)
    edge = 0.55 * close + 0.45 * wide
    support = np.abs(
        0.5 * edge + 0.25 * np.roll(edge, 1, 1) + 0.25 * np.roll(edge, -1, 1)
    )
    support -= 0.75 * (shift / 0.37) ** 2
    support[r < 0.32] = -1
    pick = shift[np.argmax(support, axis=0), 0]
    moved = radius + 0.55 * pick + 0.225 * np.roll(pick, 1) + 0.225 * np.roll(pick, -1)
    return 0.6 * moved + 0.2 * np.roll(moved, 1) + 0.2 * np.roll(moved, -1)


def propose(gray, x, y, w, *, upright=False):
    """Return one body polygon in image coordinates, or abstain if ambiguous."""
    h, d = gray.shape
    if not (0 <= x < d and 0 <= y < h and 12 <= w <= max(h, d)):
        return None
    x, y, w = map(float, (x, y, w))
    g = gray.astype("f")
    image = cv.GaussianBlur(g, (0, 0), max(0.65, w * 0.023))
    dx, dy, nx, ny, length, width, angle, radii = silhouettes()
    a, b = dx * w + x, dy * w + y
    inside = (a >= 1) & (a < d - 1) & (b >= 1) & (b < h - 1)
    # Head edges must not count as evidence for the torso.
    usable = inside & (dx**2 + dy**2 >= 0.4**2)
    count = usable.sum(1)

    def sample(f, src=image):
        dist = w * 0.08 * f
        return cv.remap(
            src,
            a + nx * dist,
            b + ny * dist,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    def average(v):
        return (v * usable).sum(1) / (count + 1)

    outer_a, inner_a, inner_b, outer_b = map(sample, [-2, -0.6, 0.6, 2])
    # Signed differences let opposite gradients from alternating clutter
    # cancel along the arc while allowing either foreground polarity.
    step = (inner_b - inner_a) * 0.55 + (outer_b - outer_a) * 0.45
    z = np.clip(step / 38, -1, 1)
    edge = average(abs(np.roll(z, 1, axis=1) + z + np.roll(z, -1, axis=1)) / 3)
    similarity = appearance(g, x, y, w)
    u, v = sample(-2, similarity), sample(2, similarity)
    # Weak priors prefer bodies extending below the face and leave room
    # for foreshortening, reclining and cropped subjects.
    score = (
        0.70 * edge
        + 0.125 * average(u - v)
        + 0.05 * average(u)
        - 0.05 * (1 - inside.mean(1))
        + 0.06 * np.minimum(1, length)
        + 0.075 * np.sin(angle)
        + 0.04 * np.minimum(1, 2 * length * width)
    )
    # Require boundary support beyond the reach of the head. Its own rim
    # alone can otherwise support a large outward-facing ellipse.
    distal = inside & (dx**2 + dy**2 > 0.65**2)
    supported = distal & (np.abs(z) > 0.35)
    score[(count < 12) | (supported.sum(axis=1) < 6)] = -np.inf
    if upright:
        # Conditional refit when a second, independently supported vertical
        # torso conflicts with a lateral explanation for the first one.
        score[(np.sin(angle) < 0.86) | (width > 0.50)] = -np.inf
    if score.max() < 0.55:
        return None
    weights = np.exp((score - score.max()) / 0.042)
    weights /= weights.sum()
    resultant = abs(np.sum(weights * np.exp(1j * angle)))
    if resultant < 0.45:
        return None
    # Aggregate extents about the common anchor, giving long tails of
    # supported hypotheses some weight without splicing unrelated contours.
    radius = np.cbrt((weights[:, None] * np.maximum(0.30, radii) ** 3).sum(0))
    theta = np.arange(48) * np.pi / 24
    radius = refine(image, x, y, w, radius, theta)
    xy = np.stack(
        [x + w * radius * np.cos(theta), y + w * radius * np.sin(theta)], axis=1
    )
    contour = xy.clip(0, [d - 1, h - 1]).astype("f")
    tol = 0.015 * w
    while len(contour) > 12:
        contour = cv.approxPolyDP(contour, tol, True)[:, 0]
        tol *= 1.25
    if len(contour) < 3 or cv.contourArea(contour) < 0.25 * w * w:
        return None
    return contour


def consensus(gray, x, y, width, *, upright=False):
    """Retain only extents supported at two or more nearby anchor scales.

    Radii are uncertain at the 160-pixel input scale. A single ellipse
    stretching to an unrelated edge must not enlarge the resulting contour.
    """
    support = np.zeros_like(gray, dtype=np.uint8)
    for factor in (0.8, 0.9, 1, 1.12, 1.25):
        polygon = propose(gray, x, y, width * factor, upright=upright)
        if polygon is None:
            continue
        mask = np.zeros_like(support)
        cv.fillPoly(mask, [np.rint(polygon).astype("i4")], 1)
        support += mask
    contours, _ = cv.findContours(
        (support >= 2).astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv.contourArea)
    if (
        cv.pointPolygonTest(contour, (float(x), float(y)), False) < 0
        or cv.contourArea(contour) < 0.22 * width**2
    ):
        return None
    tol = 0.6
    while len(contour) > 12:
        contour = cv.approxPolyDP(contour, tol, True)
        tol *= 1.35
    return contour.reshape(-1, 2).astype("f") if len(contour) >= 3 else None
