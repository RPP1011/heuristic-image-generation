"""Fallback for button eyes and an offset snout under a hair bow or hood.

Keep the original plush_shape search for ear-supported identifications.
For an obscured ear we require three distinct facial marks in an
uninterrupted field and a separate enclosing edge around the face.
"""

import cv2 as cv
import numpy as np

from . import plush_shape as toy


def triangles(g):
    """Propose pairs of small round eyes and an independently larger nose."""
    a = toy._marks(g)
    a = a[(a[:, 5] > 42) & (a[:, 6] > 14)]
    eyes = a[
        (a[:, 5] > 50) & (a[:, 6] > 33) & (a[:, 6] > 0.5 * a[:, 5]) & (a[:, 2] > 1.4)
    ]
    if len(eyes) < 2:
        return
    x, y, r, _, v, c, f = eyes.T
    i, j = np.where(
        (x[:, None] < x[None, :])
        & (r[:, None] <= r[None, :] * 1.5)
        & (r[None, :] <= 1.5 * r[:, None])
    )
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    k = (
        (d >= 10)
        & (d < 42)
        & (abs(y[i] - y[j]) < 0.40 * d)
        & (np.maximum(r[i], r[j]) < d * 0.18)
        & (np.minimum(r[i], r[j]) > d * 0.065)
        & (abs(v[i] - v[j]) < 0.5 * np.minimum(c[i], c[j]))
        & (np.maximum(c[i], c[j]) < 1.4 * np.minimum(c[i], c[j]))
    )
    x, y, r, _, v, c, f = a.T
    for p, q in zip(eyes[i[k]], eyes[j[k]]):
        dx, dy = (q - p)[:2]
        dist = dx**2 + dy**2
        u = x - (p[0] + q[0]) / 2
        w = y - (p[1] + q[1]) / 2
        offset = (dx * u + dy * w) / dist
        depth = (dx * w - dy * u) / dist
        t = (
            (abs(offset) < 0.48)
            & (depth > 0.22)
            & (depth < 0.78)
            & (r > max(p[2], q[2]))
            & (r < 0.30 * np.sqrt(dist))
            & (r > 0.135 * np.sqrt(dist))
            & (f > 0.25 * c)
            & (abs(v - (p[4] + q[4]) * 0.5) < 0.5 * min(p[5], q[5]))
        )
        for nose in a[t]:
            yield p, q, nose


def face(gray, p, q, n):
    """Check an isolated triangle on fur. Permit the muzzle to face sideways."""
    dx, dy = (q - p)[:2]
    dist = dx**2 + dy**2
    u, w = (n - (p + q) * 0.5)[:2]
    offset = (dx * u + dy * w) / dist
    depth = (dx * w - dy * u) / dist
    y, x = np.mgrid[-12:13, -12:13] / 12
    aligned = toy._patch(gray, p, q)
    patch = aligned[20:45, 20:45].astype(float)
    keep = (((abs(x) - 0.5) ** 2 + y * y) > 0.25**2) & (
        (x - offset) ** 2 + (y - depth) ** 2 > 0.33**2
    )
    field = patch[keep & (y < 0.55) & (y > -0.42) & (abs(x) < 0.78)]
    forehead = patch[keep & (y < 0.16) & (y > -0.38) & (abs(x) < 0.69)]
    contrast = min(p[5], q[5], n[5])
    cores = np.array([p[4], q[4], n[4]])
    rings = cores + [p[5], q[5], n[5]]
    if np.ptp(rings) > 0.5 * contrast or np.ptp(cores) > 0.55 * contrast:
        return
    if forehead.std() > 0.3 * contrast:
        return
    drop = (field.mean() - field) / contrast
    if drop.max() > 0.8 or (drop > 0.5).mean() > 0.045:
        return
    # The face must be bounded beyond the triangle. Three dots on a
    # plain field have no supporting arcs at the sides or above the eyes.
    angles = np.linspace(0.75 * np.pi, 2.25 * np.pi, 28)
    radii = np.arange(9, 23)[:, None]
    outline = cv.remap(
        aligned,
        (32 + 1.16 * radii * np.cos(angles)).astype("f"),
        (32 + radii * np.sin(angles)).astype("f"),
        cv.INTER_LINEAR,
    ).astype("f")
    supported = np.abs(outline[3:] - outline[:-3]).max(0) > 25
    if min(g.mean() for g in np.array_split(supported, 3)) < 0.4:
        return
    return float(1 - forehead.std() / contrast)


def detect(gray, image=None):
    out = []
    for p, q, nose in triangles(gray):
        score = face(gray, p, q, nose)
        if score is None:
            continue
        parts = toy._parts(gray, p, q, nose, ())
        # An upright toy may tip its head independently of its torso. Keep
        # a quarter of the displacement implied by the 2.65-spacing torso
        # center in plush_shape, preserving its fitted contour.
        parts[0][1][:, 0] += 0.75 * 2.65 * (q[1] - p[1])
        family = [
            (name, np.clip(poly / gray.shape[::-1], 0, 1)) for name, poly, *_ in parts
        ]
        if any(
            cv.contourArea((v * gray.shape[::-1]).astype("f")) < 1 for _, v in family
        ):
            continue
        out.append(
            (
                score,
                family,
                "isolated rounded eyes and wider offset muzzle",
                {"method": "three dark marks with consistent surround"},
            )
        )
    return out
