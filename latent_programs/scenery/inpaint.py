"""Deterministic exemplar filling on a grid of quantized 4×4 image cells."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage


def _windows(values, radius):
    """Rows, columns, patch rows, patch columns, optional channels."""
    width = 2 * radius + 1
    pads = [(radius, radius)] * 2 + [(0, 0)] * (values.ndim - 2)
    padded = np.pad(values, pads, mode="edge")
    windows = sliding_window_view(padded, (width, width), axis=(0, 1))
    return np.moveaxis(windows, (-2, -1), (2, 3))


def _source(y, x, centers, patches, context, query):
    """Match the visible overlap, preferring nearby donors on the same row."""
    dy, dx = (centers - (y, x)).T
    penalty = 0.06 * dy**2 + 0.002 * dx**2
    # Bound the search cost while retaining a wider horizontal search.
    limit = min(len(centers), 512)
    ids = np.argpartition(penalty, limit - 1)[:limit]
    ref = query[context]
    # Gather only the overlap. Pattern IDs are categorical, never distances.
    rows, cols = np.nonzero(context)
    samples = patches[ids[:, None], rows, cols]
    color = samples[..., :3] - ref[:, :3]
    error = np.einsum("ijk,ijk->i", color, color)
    gain = samples[..., 4] - ref[:, 4]
    error += 0.35 * np.einsum("ij,ij->i", gain, gain)
    mismatch = samples[..., 3] != ref[:, 3]
    error += (mismatch * (0.025 * ref[:, 4] ** 2)).sum(axis=1)
    cost = error / len(ref) + penalty[ids]
    return centers[ids[cost.argmin()]]


def fill(grid, missing):
    """Return (filled uint8 grid, integer donor[y,x] = (source_y, source_x)).

    Copy complete cells, including color, detail pattern and gain. No blending.
    Every donor is originally known. Existing pixels have identity donors.
    Newly filled cells inform the next match but never become donor patches.
    If even a 3×3 source patch is unavailable, use nearest known cells.
    """
    grid = np.asarray(grid)
    missing = np.asarray(missing)
    if grid.ndim != 3 or grid.shape[-1] != 5 or grid.dtype != np.uint8:
        raise ValueError("expected a uint8 H×W×5 grid")
    if missing.shape != grid.shape[:2] or missing.dtype != bool:
        raise ValueError("expected an H×W boolean mask")
    known = ~missing
    if not known.any():
        raise ValueError("at least one known cell is required")
    h, w = known.shape
    donor = np.moveaxis(np.indices((h, w), dtype=np.int32), 0, -1)
    out = np.zeros_like(grid)
    out[known] = grid[known]
    if not missing.any():
        return out, donor

    for radius in (2, 1):
        valid = _windows(known, radius).all(axis=(2, 3))
        if valid.any():
            break
    else:
        nearest = ndimage.distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        return grid[tuple(nearest)], np.moveaxis(nearest, 0, -1)

    centers = np.argwhere(valid)
    patches = _windows(out, radius)[valid].astype(np.float32)
    width = 2 * radius + 1
    remaining = int(missing.sum())
    while remaining:
        # Choose an overlap close to half the patch, balancing contextual
        # evidence and progress. Edge padding counts only for this priority.
        fraction = ndimage.uniform_filter(known.astype("f"), width, mode="nearest")
        priority = np.where(known, -1, fraction * (1 - fraction))
        y, x = np.unravel_index(priority.argmax(), known.shape)
        ys = slice(max(0, y - radius), min(h, y + radius + 1))
        xs = slice(max(0, x - radius), min(w, x + radius + 1))
        rows = np.arange(ys.start, ys.stop) - y
        cols = np.arange(xs.start, xs.stop) - x
        context = np.zeros((width, width), bool)
        context[np.ix_(rows + radius, cols + radius)] = known[ys, xs]
        query = np.zeros((width, width, 5), np.float32)
        query[np.ix_(rows + radius, cols + radius)] = out[ys, xs]
        sy, sx = _source(y, x, centers, patches, context, query)
        iy, ix = np.nonzero(~known[ys, xs])
        ty, tx = ys.start + iy, xs.start + ix
        dy = np.clip(sy + ty - y, 0, h - 1)
        dx = np.clip(sx + tx - x, 0, w - 1)
        donor[ty, tx] = np.column_stack((dy, dx))
        out[ty, tx] = grid[dy, dx]
        known[ty, tx] = True
        remaining -= len(ty)
    return out, donor
