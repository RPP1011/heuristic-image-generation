"""Locate resting cats from paired sloping lids, brow stripes and the nose bridge."""

import cv2 as cv
import numpy as np

from .animal_body import consensus
from .feline import face, score_pair
from .feline_parts import outlines

ANGLES = np.array([-0.95, -0.65, -0.35, 0, 0.35, 0.65, 0.95])


def _stroke_filters(angle):
    """A closed lid has a bright margin on both sides of a thinner dark line."""
    yy, xx = np.mgrid[-5:6, -5:6]
    u = xx * np.cos(angle) + yy * np.sin(angle)
    v = yy * np.cos(angle) - xx * np.sin(angle)

    def line(k):
        kernel = np.clip(1 - abs(v - k), 0, 1) * (abs(u) < 3.2)
        return kernel / kernel.sum()

    return [(line(k) - line(0)).astype("f") for k in (-2.4, 2.4)]


FILTERS = [_stroke_filters(angle) for angle in ANGLES]


def _strokes(gray):
    g = gray.astype("f")
    h, w = g.shape
    st = []
    for a, b in FILTERS:
        st.append(np.minimum(cv.filter2D(g, -1, a), cv.filter2D(g, -1, b)))
    z = np.maximum.reduce(st)
    y, x = np.where((z > 45) & (z == cv.dilate(z, np.ones((5, 5), "u1"))))
    keep = (x > 0.1 * w) & (x < 0.9 * w) & (y > 0.13 * h) & (y < 0.90 * h)
    y, x = y[keep], x[keep]
    angle = ANGLES[np.argmax([a[y, x] for a in st], axis=0)]
    return np.column_stack([x, y, z[y, x], angle])


def _pairs(strokes):
    """Test convergence toward the nose relative to the tilted eye axis."""
    if len(strokes) < 2:
        return
    x, y, z, a = strokes.T
    i, j = np.triu_indices(len(x), 1)
    i, j = np.where(x[i] < x[j], i, j), np.where(x[i] < x[j], j, i)
    dx = x[j] - x[i]
    dy = y[j] - y[i]
    d = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    keep = (
        (d > 13)
        & (d < 47)
        & (abs(angle) < 0.57)
        & (abs(a[i] - angle - 0.32) < 0.34)
        & (abs(a[j] - angle + 0.32) < 0.34)
        & (a[i] - a[j] >= 0.32)
        & (z[i] + z[j] > 135)
    )
    for left, right in zip(i[keep], j[keep]):
        yield strokes[left], strokes[right]


def _chip(g, p, q):
    """Derotate and scale to 16 pixels between eyelid centers."""
    y, x = np.mgrid[-12:18, -16:17].astype("f") / 16
    center = (p + q)[:2] / 2
    a, b = (q - p)[:2]
    return cv.remap(
        g,
        (center[0] + x * a - y * b).astype("f"),
        (center[1] + x * b + y * a).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")


def _striped(g):
    # Check again after resizing so dense fine texture does not look like lids.
    lids = g[:, [8, 24]]
    if np.min(np.minimum(lids[10], lids[14]) - lids[12]) < 25:
        return False
    # At least one dark vertical fur ridge on each side of the forehead.
    brow = g[3:9]
    ridges = (np.minimum(brow[:, :-4], brow[:, 4:]) - brow[:, 2:-2]).mean(0)
    peaks = (
        np.flatnonzero(
            (ridges[1:-1] > 18)
            & (ridges[1:-1] > ridges[:-2])
            & (ridges[1:-1] >= ridges[2:])
        )
        + 1
    )
    if (
        len(peaks) < 4
        or not np.any((peaks >= 4) & (peaks < 12))
        or not np.any((peaks >= 17) & (peaks < 25))
    ):
        return False
    # Smooth bridge between darker edges extending down from the inner eyes.
    nose = g[15:22]
    bridge = nose[:, 14:19]
    flank = max(nose[:, 9:14].mean(0).min(), nose[:, 19:24].mean(0).min())
    if bridge.std() > 30 or bridge.mean() - flank < 20:
        return False
    # The chin should be brighter than the space below the cheeks.
    chin = g[24:29]
    return (
        chin[:, 12:21].mean() - 0.5 * (chin[:, 1:7].mean() + chin[:, 26:32].mean()) > 22
    )


def _eyelid(stroke, d):
    x, y, _, angle = stroke
    c, s = np.cos(angle), np.sin(angle)
    poly = np.array(
        [
            [-0.20, 0],
            [-0.09, -0.045],
            [0.08, -0.05],
            [0.2, 0],
            [0.05, 0.055],
            [-0.10, 0.04],
        ]
    )
    return poly @ np.array([[c, s], [-s, c]]) * d + [x, y]


def _tabbies(gray):
    h, w = gray.shape
    for p, q in _pairs(_strokes(gray)):
        dx, dy = (q - p)[:2]
        d = np.hypot(dx, dy)
        x, y = (p + q)[:2] / 2
        if min(x, w - x, y, h - y) < 0.8 * d or not _striped(_chip(gray, p, q)):
            continue
        t = np.arctan2(dy, dx)
        width = 3.9 * d
        center = [x, y] - 3 * width / 80 * np.array([-np.sin(t), np.cos(t)])
        ears = score_pair(face(gray, *center, width, t))
        strength = [ear[0] for ear in ears]
        if min(strength) < 22 or sum(strength) < 60:
            continue
        obs = {
            "center": center,
            "size": width,
            "angle": t,
            "ears": ears,
            "offset_cells": True,
        }
        score = float((p[2] + q[2]) / 100 + sum(strength) / 50)
        yield score, obs, [_eyelid(s, d) for s in (p, q)]


def _blazes(gray):
    """Follow a narrow pale forehead blaze expanding into one whisker pad."""
    h, w = gray.shape
    for level in range(90, 210, 20):
        _, labels, stats, centers = cv.connectedComponentsWithStats(
            (gray > level).astype("u1")
        )
        x, y, a, b, area = stats.T
        valid = (
            (a > 11)
            & (a < 52)
            & (b >= 13)
            & (b < 48)
            & (a > 0.6 * b)
            & (a < 1.6 * b)
            & (area > 0.17 * a * b)
            & (area < 0.57 * a * b)
            & (x > 0.5 * b)
            & (y > 0)
            & (x + a < w - 0.5 * b)
            & (y + b < h - 0.7 * b)
            & (centers[:, 1] > y + 0.54 * b)
        )
        for i in np.flatnonzero(valid):
            left, top, width, d = map(int, stats[i, :4])
            v, u = np.where(labels[top : top + d, left : left + width] == i)
            upper = v < 0.48 * d
            if (
                upper.sum() < 0.07 * d**2
                or np.ptp(u[upper]) > d * 0.47
                or np.ptp(u[~upper]) < 0.58 * d
            ):
                continue
            axis = float(u[upper].mean())
            offset = axis - u[v > 0.65 * d].mean()
            if abs(offset) < 0.12 * d:
                continue
            yield left + axis, top, d, 1 if offset > 0 else -1


def _bicolor(gray):
    for x, y, d, side in _blazes(gray):
        # Orient so the white pad is on the left. Both sockets must be
        # darker than the bridge, but neither should be a uniform void.
        v, u = np.mgrid[-15:19, -30:31].astype("f") / 24
        g = cv.remap(
            gray,
            x + side * d * u,
            y + d * (v + 0.5),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")
        bridge = g[8:18, 28:32].mean()
        left, right = g[8:18, 14:25], g[8:18, 36:47]
        if min(left.std(), right.std()) < 7:
            continue
        pad = g[21:25, 20:28].mean()
        rim = max(g[15:19, 18:27].mean(), g[29:33, 18:27].mean())
        flanks = max(g[16:28, 2:10].mean(), g[16:28, 48:56].mean())
        contrast = min(bridge - max(left.mean(), right.mean()), pad - rim, pad - flanks)
        if contrast < 65 or contrast < 3 * np.abs(left - right[:, ::-1]).mean():
            continue
        # With one whisker pad visible, allow a slight offset of the blaze.
        center = np.array([x - 0.09 * side * d, y + 0.40 * d])
        width = 2.3 * d
        ears = score_pair(face(gray, *center, width, 0))
        strength = [ear[0] for ear in ears]
        if min(strength) < 16 or sum(strength) < 38:
            continue
        obs = {
            "center": center,
            "size": width,
            "angle": 0,
            "ears": ears,
            "offset_cells": True,
        }
        yield float(contrast / 60 + sum(strength) / 50), obs, []


def propose(gray):
    seen = []
    for score, obs, eyes in sorted(
        [*_tabbies(gray), *_bicolor(gray)], key=lambda item: -item[0]
    ):
        c, w = obs["center"], obs["size"]
        if any(np.linalg.norm(c - p) < 0.4 * w for p in seen):
            continue
        seen.append(c)
        head, *details = outlines(gray, obs)
        details.extend(("closed_eye", poly) for poly in eyes)
        body = consensus(gray, *c, w)
        root = [("cat", body)] if body is not None else []
        yield score, [*root, head, *[(role, poly, len(root)) for role, poly in details]]
