"""Deterministic recursive cuts of a 3D depth shell using only observed XYZ."""

from operator import index

import numpy as np
from scipy.spatial import cKDTree


def _edges(xyz):
    tree = cKDTree(xyz)
    distances = tree.query(xyz, k=2)[0][:, 1]
    spacing = np.median(distances)
    if spacing <= 0:
        raise ValueError("expected distinct shell points")
    a, b = tree.query_pairs(1.8 * spacing, output_type="ndarray").T
    # On a cubic lattice, face contacts carry unit weight and edge and
    # corner contacts still support sparse surfaces, but more weakly.
    delta = (xyz[a] - xyz[b]) / spacing
    square = np.einsum("ij,ij->i", delta, delta)
    return a, b, np.exp(-2 * np.maximum(square - 1, 0)), spacing


def _proposal(xyz, ids, edges):
    """Find the cheapest axis cut of a single active branch."""
    if len(ids) < 2:
        return None
    a, b, w, spacing = edges
    active = np.zeros(len(xyz), bool)
    active[ids] = True
    keep = active[a] & active[b]
    a, b, w = a[keep], b[keep], w[keep]
    ranks = np.empty(len(xyz), np.intp)
    best = None
    for axis in range(3):
        levels, inv, sizes = np.unique(
            xyz[ids, axis], return_inverse=True, return_counts=True
        )
        if len(levels) < 2:
            continue
        ranks[ids] = inv.ravel()
        lo, hi = np.minimum(ranks[a], ranks[b]), np.maximum(ranks[a], ranks[b])
        # Each edge crosses exactly the thresholds from lo through hi-1.
        added = np.bincount(lo, w, minlength=len(levels))
        removed = np.bincount(hi, w, minlength=len(levels))
        crossing = np.maximum((added - removed).cumsum()[:-1], 0)
        crossing[crossing < 1e-9] = 0
        left = sizes.cumsum()[:-1]
        right = len(ids) - left
        mass = left * right / len(ids)
        # Prefer a junction at a change in thickness to cutting halfway
        # down a uniformly thin protrusion. Cap this preference at 3x.
        ratio = np.minimum(sizes[:-1], sizes[1:]) / np.maximum(sizes[:-1], sizes[1:])
        junction = np.maximum(1 / 3, np.sqrt(ratio))
        gap = np.maximum(1, np.diff(levels) / spacing)
        score = (crossing + 0.05) * junction / (mass**0.7 * gap)
        # Small isolated sampling artifacts should not consume a slot.
        score[np.minimum(left, right) < max(2, len(xyz) // 100)] += 100
        k = int(np.argmin(score))
        if best is None or score[k] < best[0]:
            best = (
                float(score[k]),
                axis,
                float((levels[k] + levels[k + 1]) / 2),
                float(crossing[k]),
            )
    return best


def divide(xyz, count=5):
    """Return contiguous leaf IDs per point and a JSON-compatible split list.

    Input is a unique point cloud, normally a 32-grid six-view shell. Paths
    start at ''. Append 0 for coordinate <= cut and 1 for coordinate > cut.
    Final labels follow lexicographic path order. A group may be disconnected
    if the budget is exhausted before all its pieces can be separated.
    """
    xyz = np.asarray(xyz, dtype=float)
    count = index(count)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite N x 3 coordinates")
    if not 1 <= count <= len(xyz):
        raise ValueError("expected between one and N groups")
    if count == 1:
        return np.zeros(len(xyz), np.int32), []
    edges = _edges(xyz)
    leaves = {"": np.arange(len(xyz))}
    candidates = {"": _proposal(xyz, leaves[""], edges)}
    trace = []
    for step in range(count - 1):
        # Best first across all live branches, reusing unaffected proposals.
        if not candidates:
            raise ValueError("fewer distinct positions than requested groups")
        path = min(candidates, key=lambda p: (candidates[p][0], p))
        cost, axis, cut, crossing = candidates.pop(path)
        ids = leaves.pop(path)
        low = xyz[ids, axis] <= cut
        children = (ids[low], ids[~low])
        trace.append(
            {
                "path": path,
                "axis": axis,
                "cut": cut,
                "sizes": list(map(len, children)),
                "crossing": crossing,
                "cost": cost,
            }
        )
        for side, child in enumerate(children):
            key = path + str(side)
            leaves[key] = child
            if step + 2 < count and len(child) > 1:
                proposal = _proposal(xyz, child, edges)
                if proposal is not None:
                    candidates[key] = proposal
    labels = np.empty(len(xyz), dtype=np.int32)
    for i, path in enumerate(sorted(leaves)):
        labels[leaves[path]] = i
    return labels, trace
