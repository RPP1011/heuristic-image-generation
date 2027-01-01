"""Extract repeated short transverse ridges directly on the luminance grid.

This module returns measured patches and local evidence only. It does not
accept earlier scene bindings or infer a type, owner, or confidence.
"""

import cv2 as cv
import numpy as np


def _reversals(grid):
    """Response at each local crest or groove after averaging along a line."""
    smooth = cv.blur(grid, (3, 1))
    d = np.diff(smooth, axis=0)
    strength = np.zeros_like(smooth)
    strength[1:-1] = np.maximum(np.minimum(d[:-1], -d[1:]), np.minimum(-d[:-1], d[1:]))
    return strength


def _intervals(band):
    # Accumulate intervals separately down each column. An oblique groove can
    # shift the phase from one column to its neighbor.
    up = band[1:-1] - band[:-2]
    down = band[1:-1] - band[2:]
    relief = np.minimum(up, down)
    cols, rows = np.nonzero((relief > 3).T)
    intervals = np.diff(rows)[np.diff(cols) == 0]
    if not intervals.size:
        return 0.0, 0.0, 0.0
    return (
        float(len(rows) / band.shape[1]),
        float(np.median(intervals)),
        float(intervals.std()),
    )


def _ends(grid, x, y, w, h):
    """Measure the two flanks separately, preserving their polarities."""
    values = {}
    for side, col, step in (("left", x, -1), ("right", x + w - 1, 1)):
        if not 0 <= col + step * 3 < grid.shape[1]:
            continue
        line = grid[y : y + h]
        diff = line[:, col - step * 2] - line[:, col + step * 3]
        values[side + "_drop"] = float(np.median(diff))
        values[side + "_support"] = float(np.mean(diff > 6))
    return values


def candidates(gray):
    """Return thumbnail polygons with numeric measurements of the enclosed texture.

    The grid is in edge coordinates, so a pixel at column x covers [x,x+1].
    Reversals within a short horizontal strip vote for a local ridge field.
    A compact connected field yields one patch, independent of its neighbors.
    If either flank is cropped, its drop and support measurements are omitted.
    Pitch is the median vertical separation between consecutive bright crests.
    Changes are measured in grayscale levels, support and density as fractions.
    """
    if min(gray.shape) < 8:
        return []
    grid = np.asarray(gray, dtype="f")
    strength = _reversals(grid)
    coverage = cv.blur((strength > 3).astype("f"), (5, 13))
    regions = cv.morphologyEx(
        (coverage > 0.42).astype("u1"), cv.MORPH_CLOSE, np.ones((5, 3), "u1")
    )
    if cv.countNonZero(regions) < 40:
        return []
    _, _, stats, _ = cv.connectedComponentsWithStats(regions)
    result = []
    for x, y, w, h, area in stats[1:].tolist():
        if area < 40 or w < 4 or h < 11:
            continue
        crop = grid[y : y + h, x : x + w]
        count, pitch, jitter = _intervals(crop)
        dy = np.diff(crop, axis=0)
        dx = np.diff(crop, axis=1)
        reversal = strength[y : y + h, x : x + w]
        poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)
        features = dict(
            width=w,
            height=h,
            fill=area / (w * h),
            coverage=float(np.mean(reversal > 3)),
            peak_density=float(coverage[y : y + h, x : x + w].max()),
            crest_count=count,
            pitch=pitch,
            pitch_spread=jitter,
            mean_luminance=float(crop.mean()),
            luminance_spread=float(crop.std()),
            longitudinal_change=float(np.abs(dy).mean()),
            transverse_change=float(np.abs(dx).mean()),
            synchrony=float(np.mean(np.abs(dy.mean(1))) / max(1.0, np.abs(dy).mean())),
            **_ends(grid, x, y, w, h),
        )
        result.append((poly, features))
    return result
