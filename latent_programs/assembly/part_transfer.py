"""Associate two partitions in a common frame without known correspondences.

The five IDs on either side are local group indices. Matching uses only their
point sets. The independent probe cloud is used exclusively for scoring.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

GROUPS = 5


def _cloud(points):
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected a nonempty array of finite XYZ coordinates")
    return x


def _partition(points, ids):
    x = _cloud(points)
    ids = np.asarray(ids)
    if ids.shape != (len(x),) or not np.isin(ids, np.arange(GROUPS)).all():
        raise ValueError("expected one group index in 0..4 per point")
    return x, ids.astype(int)


def _features(x, ids, simple):
    groups = np.unique(ids)
    parts = [x[ids == i] for i in groups]
    centers = np.stack([p.mean(axis=0) for p in parts])
    features = [centers]
    if not simple:
        boxes, shapes = [], []
        for part, center in zip(parts, centers, strict=True):
            local = part - center
            # Center-relative 90% box limits sensitivity to distant samples.
            boxes.append(np.quantile(local, [0.05, 0.95], axis=0).ravel())
            # Square root of the covariance retains orientation in the common
            # frame and has units of length, including for rank-deficient parts.
            values, axes = np.linalg.eigh(local.T @ local / len(part))
            shapes.append(((axes * np.sqrt(values.clip(min=0))) @ axes.T).ravel())
        features.extend([np.stack(boxes) / np.sqrt(2), np.stack(shapes)])
    return groups, features


def transfer(original_xyz, original_ids, new_xyz, new_ids, *, simple=False):
    """Assign nonempty groups one-to-one by minimum total distance.

    Cost is centroid distance plus RMS corner displacement of centered robust
    boxes plus Frobenius distance between covariance square roots. With
    simple=True only centroid distance is used. The rectangular assignment
    matches every group on the smaller side. Absent or unmatched sources get
    -1 in match and None in cost. Exact ties can be ambiguous.
    """
    a, left = _features(*_partition(original_xyz, original_ids), simple)
    b, right = _features(*_partition(new_xyz, new_ids), simple)
    costs = sum(cdist(u, v) for u, v in zip(left, right, strict=True))
    rows, cols = linear_sum_assignment(costs)
    match = [-1] * GROUPS
    cost = [None] * GROUPS
    for i, j in zip(rows, cols, strict=True):
        match[a[i]] = int(b[j])
        cost[a[i]] = float(costs[i, j])
    return {"match": match, "cost": cost}


def consistency(original_xyz, original_ids, new_xyz, new_ids, mapping, probe_xyz):
    """Score agreement on independent probe points via two nearest neighbors.

    Supply either the transfer dictionary or its match list. Each nonempty
    union contributes equally to the source-group mean. A missing match
    predicts empty support, so a probed but lost source group scores zero.
    An unmatched target has no source row and can displace other assignments.
    Agreement measures repeatability, with no semantic supervision.
    """
    a, aid = _partition(original_xyz, original_ids)
    b, bid = _partition(new_xyz, new_ids)
    probe = _cloud(probe_xyz)
    match = np.asarray(mapping["match"] if isinstance(mapping, dict) else mapping)
    if match.shape != (GROUPS,) or not np.isin(match, np.arange(-1, GROUPS)).all():
        raise ValueError("expected five target indices in -1..4")
    matched = match[match >= 0]
    if len(np.unique(matched)) != len(matched):
        raise ValueError("target indices must be unique except for -1")
    first = aid[cKDTree(a).query(probe)[1]]
    second = bid[cKDTree(b).query(probe)[1]]
    scores = []
    for i, j in enumerate(match):
        u, v = first == i, second == j
        union = int(np.count_nonzero(u | v))
        scores.append(int(np.count_nonzero(u & v)) / union if union else None)
    return {
        "mean": float(np.mean([s for s in scores if s is not None])),
        "per_group": scores,
    }
