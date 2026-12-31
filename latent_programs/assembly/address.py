"""Recover point addresses from the five boxes alone, without the encoder trace.

A separating plane keeps every box intact. Restricting any valid original cut
tree to a subset of its leaves still gives a valid tree after unary branches
are removed. Thus any clean split, including the widest one, can be taken
greedily on a guillotine layout. The original order of cuts need not survive.
"""

import numpy as np

from .range_words import canonical


def _plane(boxes, ids):
    """Largest empty gap, then most balanced, then lowest axis and threshold."""
    choices = []
    for axis in range(3):
        ordered = sorted(ids, key=lambda i: boxes[i, axis])
        end = -1
        for k in range(1, len(ids)):
            end = max(end, int(boxes[ordered[k - 1], axis + 3]) + 1)
            start = int(boxes[ordered[k], axis])
            if end <= start:
                choices.append(
                    (
                        end - start,
                        abs(2 * k - len(ids)),
                        axis,
                        (end + start) / 32 - 1,
                        sorted(ordered[:k]),
                        sorted(ordered[k:]),
                    )
                )
    return min(choices, default=None)


def _costs(boxes, xyz):
    """Containment first, then squared distance to the nearest continuous box."""
    lo = boxes[:, :3] / 16 - 1
    hi = (boxes[:, 3:6] + 1) / 16 - 1
    pos = xyz[:, None, :]
    delta = np.maximum(0, np.maximum(lo - pos, pos - hi))
    dist2 = np.einsum("ijk,ijk->ij", delta, delta)
    # Include the final outer face of the canonical domain in voxel 31.
    inside = ((pos >= lo) & ((pos < hi) | ((pos == 1) & (hi == 1)))).all(axis=2)
    return np.where(inside, -1.0, dist2)


def address(records, xyz):
    """Return canonical int32 labels and four preorder binary decisions.

    records are inclusive voxel bounds and shape IDs as in range_words.unpack.
    xyz contains continuous XYZ rows in the normalized canonical frame. Planes
    use strict '< cut' for the left child. Once no plane separates a subtree,
    recursively compare nearest-box costs, preferring lower canonical indices
    on ties. Identical boxes cannot be distinguished from geometry alone.
    """
    boxes = np.asarray(records)
    boxes = boxes[canonical(boxes)].astype(np.int64)
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite N x 3 points")
    labels = np.empty(len(xyz), dtype=np.int32)
    trace = []

    def route(path, ids, rows, costs=None):
        if len(ids) == 1:
            labels[rows] = ids[0]
            return
        split = _plane(boxes, ids) if costs is None else None
        if split is not None:
            negative_gap, _, axis, cut, left, right = split
            gap = -negative_gap
            low = xyz[rows, axis] < cut
        else:
            if costs is None:
                costs = _costs(boxes, xyz)
            axis = cut = gap = None
            k = len(ids) // 2
            left, right = ids[:k], ids[k:]
            values = costs[rows]
            low = values[:, left].min(axis=1) <= values[:, right].min(axis=1)
        trace.append(
            {
                "path": path,
                "left": left,
                "right": right,
                "axis": axis,
                "cut": cut,
                "gap": gap,
                "fallback": split is None,
            }
        )
        route(path + "0", left, rows[low], costs)
        route(path + "1", right, rows[~low], costs)

    route("", list(range(5)), np.arange(len(xyz)))
    return labels, trace
