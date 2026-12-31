"""Find candidate moving groups within each calibrated source using only codes."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import crossing


def propose(cloud, speed, o, r, camera, index):
    """Return the strongest coherent support and an equal-size spatial control."""
    uv, z = crossing.project(cloud, o, r, camera)
    field = speed.astype(float) / 8
    norm = np.linalg.norm(field, axis=1)
    valid = ((cloud[:, 5] >> 5) == index) & (z > 0) & ((uv >= 0) & (uv < 128)).all(1)
    all_ids = np.flatnonzero(valid)
    ids = np.flatnonzero(valid & (norm >= 0.65))
    if len(ids) < 8:
        return None
    a, b = cKDTree(uv[ids]).query_pairs(5.75, output_type="ndarray").T
    distance = np.linalg.norm(field[ids[a]] - field[ids[b]], axis=1)
    good = distance <= 0.6 + 0.25 * np.minimum(norm[ids[a]], norm[ids[b]])
    adj = coo_matrix(
        (np.ones(good.sum()), (a[good], b[good])), shape=(len(ids), len(ids))
    )
    count, labels = connected_components(adj, directed=False)
    strength = np.bincount(labels, np.minimum(6, norm[ids]), minlength=count)
    strength[np.bincount(labels) < 8] = 0
    if not strength.any():
        return None
    group = ids[labels == strength.argmax()]
    center = np.median(uv[group], axis=0)
    seed = group[np.linalg.norm(uv[group] - center, axis=1).argmin()]
    dist = np.linalg.norm(uv - uv[seed], axis=1)
    nearest = all_ids[np.argsort(dist[all_ids], kind="stable")[: len(group)]]
    return {
        "seed": int(seed),
        "ids": group,
        "nearest": nearest,
        "center": uv[seed].tolist(),
        "velocity": np.median(field[group], axis=0).tolist(),
    }
