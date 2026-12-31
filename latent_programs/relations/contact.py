"""Optional manual support constraint using the two decoded alpha silhouettes."""

from copy import deepcopy

import numpy as np
from PIL import Image


def _masks(alpha, sizes):
    masks = []
    for channel, size in zip(alpha, sizes, strict=True):
        mask = np.asarray(channel.resize(tuple(size), Image.Resampling.BICUBIC)) >= 128
        if not mask.any():
            raise ValueError("contact needs two nonempty silhouettes")
        masks.append(mask)
    return masks


def _profiles(a, b):
    # Exclusive bottom of A and inclusive top of B. Empty columns are ignored.
    bottom = len(a) - a[::-1].argmax(axis=0).astype(float)
    top = b.argmax(axis=0).astype(float)
    bottom[~a.any(axis=0)] = np.nan
    top[~b.any(axis=0)] = np.nan
    return bottom, top


def _offsets(bottom, top, dx):
    """Candidate y offsets for first contact, with B's origin fixed at zero."""
    left, right = max(dx, 0), min(dx + len(bottom), len(top))
    if left >= right:
        return np.empty(0)
    values = top[left:right] - bottom[left - dx : right - dx]
    return values[np.isfinite(values)]


def _rest(a, b):
    bottom, top = _profiles(a, b)
    foot, support = [np.flatnonzero(np.isfinite(p)) for p in (bottom, top)]
    # Scan horizontal translations around alignment of occupied columns.
    span = min(len(foot), len(support))
    middle = np.median(support) - np.median(foot)
    shifts = np.unique(
        np.rint(middle + len(support) * np.linspace(-0.35, 0.35, 57)).astype(int)
    )
    height = min(len(a), len(b))
    area = min(a.sum(), b.sum())
    best = None
    for dx in shifts:
        offsets = _offsets(bottom, top, dx)
        if not len(offsets):
            continue
        # A robust contact height ignores isolated protrusions. Sink by a
        # small amount so resampling does not open a visible seam.
        dy = int(np.quantile(offsets, 0.10, method="lower")) + max(
            1, round(height * 0.012)
        )
        depth = dy - offsets
        # Bound projected penetration even when a sliver sticks far out.
        if np.maximum(depth, 0).sum() > 0.025 * area:
            sorted_offsets = np.sort(offsets)
            limits = (np.cumsum(sorted_offsets) + 0.025 * area) / np.arange(
                1, len(offsets) + 1
            )
            dy = max(int(sorted_offsets[0]) + 1, int(np.floor(limits.min())))
            depth = dy - offsets
        near = np.count_nonzero(abs(depth) <= max(2, height * 0.04))
        score = (near + 0.35 * len(offsets)) / span
        score += 1.2 * (dy + len(a)) / len(b) - 0.9 * abs(dx - middle) / len(support)
        score -= 4 * np.maximum(depth, 0).sum() / area
        if best is None or score > best[0]:
            best = score, dx, dy
    if best is None:
        raise ValueError("no common support columns")
    return np.array(best[1:], dtype=int)


def _measure(layers, masks, n):
    sizes = np.array([mask.shape[::-1] for mask in masks])
    centers = np.asarray([layer["center"] for layer in layers])
    origins = np.rint(n * centers - sizes / 2).astype(int)
    dx, dy = origins[0] - origins[1]
    a, b = masks
    gaps = _offsets(*_profiles(a, b), dx) - dy
    left, top = max(0, dx), max(0, dy)
    right, bottom = np.minimum(sizes[0] + [dx, dy], sizes[1])
    count = 0
    if left < right and top < bottom:
        overlap = (
            a[top - dy : bottom - dy, left - dx : right - dx]
            & b[top:bottom, left:right]
        )
        count = int(overlap.sum())
    return {
        "center": centers.tolist(),
        "size": [layer["size"] for layer in layers],
        "shared_columns": len(gaps),
        "gap_q10_px": float(np.quantile(gaps, 0.1, method="lower"))
        if len(gaps)
        else None,
        "overlap_pixels": count,
        "overlap_fraction": float(count / min(a.sum(), b.sum())),
    }


def dock(model, program):
    """Place A atop B by editing geometry only. The original graph stays intact.

    Retain appearance, aspect and relative scale. Shrink both uniformly only
    if the combined bounds exceed 96% of the square canvas. Diagnostics use
    the program resolution and alpha >= 128. Negative gap denotes penetration
    along the vertical silhouette profiles, not necessarily opaque overlap.
    This is an image-plane support heuristic without pose or depth inference.
    """
    q = deepcopy(program)
    layers = q["layers"]
    if len(layers) != 2:
        raise ValueError("dock requires exactly two layers")
    n = int(q["resolution"])
    alpha = [model.decode_layer(layer).getchannel("A") for layer in layers]
    original = np.asarray([layer["size"] for layer in layers], dtype=float)
    factor = 1.0
    for attempt in range(8):
        sizes = np.maximum(1, np.rint(n * factor * original).astype(int))
        masks = _masks(alpha, sizes)
        if attempt == 0:
            before = _measure(layers, masks, n)
        origins = np.array([_rest(*masks), [0, 0]])
        lo = origins.min(axis=0)
        extent = (origins + sizes).max(axis=0) - lo
        if extent.max() <= 0.96 * n:
            break
        factor *= 0.955 * n / extent.max()
    else:
        raise ValueError("contact cannot fit within the canvas")
    origins += (n - extent) // 2 - lo
    centers = (origins + sizes / 2) / n
    for i, layer in enumerate(layers):
        layer["center"] = centers[i].tolist()
        layer["size"] = (original[i] * factor).tolist()
    q["draw_order"] = [1, 0]
    q["contact"] = {
        "before": before,
        "after": _measure(layers, masks, n),
        "scale": float(factor),
    }
    return q
