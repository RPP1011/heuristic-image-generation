"""Measure top-connected surfaces and the texture beyond a shared boundary."""

import cv2 as cv
import numpy as np


def _median(values, width):
    # OpenCV requires byte input for large median filters. Maintain the
    # depth coordinate when an image is taller than the usual thumbnail.
    if values.max() <= 255:
        return cv.medianBlur(values[None].astype("u1"), width)[0].astype(int)
    padded = np.pad(values, width // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1).astype(int)


def _depth(gray, mag):
    h, w = gray.shape
    local = cv.blur((mag > 6).astype("f"), (5, 5))
    # Ignore the occasional crossing wire, but preserve wide interruptions.
    opaque = local > 0.31
    first = opaque.argmax(0)
    first[~opaque.any(0)] = h
    depth = _median(first, 9)
    if (depth > h * 0.06).mean() < 0.50 or not 0.07 < depth.mean() / h < 0.80:
        return
    if (depth > h * 0.92).mean() > 0.24:
        return
    # Snap to the nearest strong transition.
    k = np.arange(-1, 5)[:, None]
    window = (depth + k).clip(0, h - 1)
    peak = mag[window, np.arange(w)] / (1 + 0.12 * abs(k))
    snap = window[peak.argmax(0), np.arange(w)]
    depth = np.where(depth > 1, snap, 1)
    return _median(depth, 5)


def _outline(depth):
    w = len(depth)
    path = np.column_stack((np.arange(w), depth)).astype("f")
    tol = 0.95
    q = cv.approxPolyDP(path, tol, False)[:, 0]
    while len(q) > 10:
        tol *= 1.2
        q = cv.approxPolyDP(path, tol, False)[:, 0]
    return np.vstack(([0, 0], [w, 0], q[::-1])).astype("f")


def candidates(gray):
    """Return thumbnail polygons and scalar measurements, with no labels."""
    h, w = gray.shape
    if min(h, w) < 32:
        return []
    image = gray.astype("f")
    dx = cv.Sobel(image, -1, 1, 0) / 8
    dy = cv.Sobel(image, -1, 0, 1) / 8
    mag = cv.magnitude(dx, dy)
    depth = _depth(gray, mag)
    if depth is None:
        return []
    y = np.arange(h)[:, None]
    inner = y < depth
    outer = ~inner
    top = image[inner]
    low = image[outer]
    cols = np.arange(w)
    boundary = mag[depth, cols]
    fine = abs(image - cv.blur(image, (3, 3)))
    smoothness = (abs(np.diff(depth)) <= 2).mean()
    above = y < depth * 0.25
    near = (y >= depth * 0.75) & inner
    if not near.any():
        return []
    below = outer & (y < depth + 0.12 * h)
    strip = (inner * image).sum(1) / inner.sum(1).clip(1)
    spread = abs(image - strip[:, None])
    vertical = (abs(dx) > 2 * abs(dy)) & (abs(dx) > 6)
    horizontal = (abs(dy) > 2 * abs(dx)) & (abs(dy) > 6)
    local = cv.blur((mag > 6).astype("f"), (7, 9))
    samples = local[(depth + round(0.07 * h)).clip(0, h - 1), cols]
    values = {
        "area_fraction": inner.mean(),
        "span_fraction": (depth > h * 0.07).mean(),
        "relative_depth_spread": depth.std() / h,
        "boundary_smoothness": smoothness,
        "boundary_level_run": (abs(np.diff(depth)) == 0).mean(),
        "boundary_edge_fraction": (boundary > 9).mean(),
        "boundary_falling_fraction": (dy[depth, cols] < -6).mean(),
        "neighbor_detail_coverage": (samples > 0.23).mean(),
        "boundary_intensity_drop": image[near].mean() - image[below].mean(),
        "interior_gradient": image[near].mean() - image[above].mean(),
        "inner_row_deviation": spread[inner].mean(),
        "inner_intensity": top.mean(),
        "intensity_difference": top.mean() - low.mean(),
        "inner_intensity_spread": top.std(),
        "outer_intensity_spread": low.std(),
        "inner_edge_fraction": (mag[inner] > 6).mean(),
        "outer_edge_fraction": (mag[outer] > 6).mean(),
        "inner_fine_detail": fine[inner].mean(),
        "outer_fine_detail": fine[outer].mean(),
        "outer_vertical_fraction": vertical[outer].mean(),
        "outer_horizontal_fraction": horizontal[outer].mean(),
        "outer_directional_balance": (horizontal[outer].sum() - vertical[outer].sum())
        / outer.sum(),
    }
    return [(_outline(depth), {name: float(x) for name, x in values.items()})]
