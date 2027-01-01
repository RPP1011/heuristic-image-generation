"""Recover aligned, concave silhouettes against smooth backgrounds.

Some small aircraft have high contrast along the body and low contrast
between an attached smoke trail and the sky. A closed-edge search can join
the entire trail. Test each residual component on its own and seek peers.
"""

import cv2 as cv
import numpy as np

from .aircraft_shape import _shorten


def field(gray):
    """Measure an open region without stipulating a sky colour."""
    upper = gray[: int(0.80 * len(gray))]
    if min(upper.shape) < 16:
        return None
    sm = cv.GaussianBlur(upper, (3, 3), 0.66)
    edges = cv.Canny(sm, 20, 48, L2gradient=True)
    if cv.countNonZero(edges) > 0.047 * edges.size:
        return None
    median = np.median(sm)
    if np.median(abs(sm - median)) <= 20:
        return float(median)


def components(source, center, gap):
    h, w = source.shape
    mask = cv.compare(source, center - gap, cv.CMP_LT)
    if cv.countNonZero(mask) > 0.33 * mask.size:
        return
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv.boundingRect(c)
        if (
            min(x, y, w - x - a, h - y - b) < 1
            or y + b > 0.92 * h
            or max(a, b) > 0.45 * w
            or min(a, b) < 12
        ):
            continue
        area = cv.contourArea(c)
        if area < 35:
            continue
        pos, (u, v), angle = cv.minAreaRect(c)
        thin, long = sorted([u, v])
        if thin < 6 or not 1.42 < long / thin < 4.6:
            continue
        hull = cv.convexHull(c)
        fill = area / (thin * long)
        solidity = area / cv.contourArea(hull)
        bend = cv.arcLength(c, True) / cv.arcLength(hull, True)
        if not (0.10 < fill < 0.46 and 0.16 < solidity < 0.68 and 1.30 < bend < 2.55):
            continue
        # The projection can follow the fuselage or the span. Agreement
        # between independent components resolves the choice modulo 180°.
        radians = np.deg2rad(angle + (90 if u < v else 0))
        yield (
            c,
            np.array(pos),
            np.array([np.cos(radians), np.sin(radians)]),
            np.array([a, b]),
            fill,
            solidity,
        )


def compatible(a, b):
    _, p, d, ext, f, s = a
    _, q, t, dims, g, r = b
    # Two halves of a single spread wing can have well separated
    # centroids. Require a nearly clear separation in at least one axis.
    if abs(t @ d) < 0.92 or np.all(abs(q - p) < 0.46 * (ext + dims)):
        return False
    return bool(
        np.all(np.minimum(ext, dims) > 0.60 * np.maximum(ext, dims))
        and abs(f - g) < 0.15
        and abs(s - r) < 0.20
    )


def detect(gray, image=None, *, peers=True):
    center = field(gray)
    if center is None:
        return []
    src = cv.cvtColor(image, cv.COLOR_RGB2GRAY) if image is not None else gray
    size = np.array(src.shape[::-1])
    results = []
    previous = []
    for gap in (30, 44, 65):
        shapes = list(components(src, center, gap))
        for obj in shapes:
            c, pos, _, ext, _, solidity = obj
            if any(
                np.linalg.norm(pos - z) < 0.50 * max(ext.max(), r) for z, r in previous
            ):
                continue
            count = sum(compatible(obj, b) for b in shapes)
            if peers and not count:
                continue
            outline = _shorten(c)
            if len(outline) < 4 or cv.contourArea(
                outline.astype("f")
            ) < 0.6 * cv.contourArea(c):
                continue
            previous.append((pos, ext.max()))
            results.append(
                (
                    0.7,
                    [("airplane", (outline + 0.5) / size)],
                    "aligned concave silhouettes in an open field",
                    {
                        "peers": int(count),
                        "contrast_gap": gap,
                        "solidity": float(solidity),
                    },
                )
            )
    return results
