"""Query a set of nearby tracks without committing every point to a single part."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def region(tracks, seed, tolerance=0.018):
    x = tracks[0]
    tree = cKDTree(x)
    dist, adj = tree.query(x, k=16)
    # Compare distances to a small patch of witnesses rather than to one noisy point.
    witnesses = adj[seed, :9]
    delta = tracks[:, :, None] - tracks[:, None, witnesses]
    radius = np.linalg.norm(delta, axis=-1)
    variation = np.sqrt(np.mean((radius - radius[:1]) ** 2, axis=0))
    score = np.median(variation, axis=1)
    # Prefer nearby surface samples in ambiguous cases (e.g., a point on the axis).
    proximity = np.linalg.norm(x - x[seed], axis=1)
    cost = np.hypot(score, 0.06 * proximity)
    good = cost <= tolerance
    good[seed] = True
    edges = good[:, None] & good[adj] & (dist < 0.06)
    a, b = np.nonzero(edges)
    graph = csr_matrix((np.ones(len(a)), (a, adj[a, b])), shape=(len(x), len(x)))
    comp = connected_components(graph, directed=False)[1]
    result = comp == comp[seed]
    return result, cost


def matched(x, seed, size):
    ids = np.argsort(np.linalg.norm(x - x[seed], axis=1), kind="stable")[:size]
    mask = np.zeros(len(x), bool)
    mask[ids] = True
    return mask
