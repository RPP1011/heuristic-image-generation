"""Independent cross-view matching of unlabeled point sets in shared units."""

import numpy as np
from scipy.spatial.distance import cdist

SEED = 39051
# Quantile positions within the sorted distances from one point to all others.
NEIGHBORS = np.array([0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.98])
LANDMARKS = np.linspace(0.025, 0.975, 21)


def describe(points):
    """Describe one cloud without a partner, coordinate registration or labels."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("expected at least two finite XYZ points")
    p = p - p.mean(axis=0)
    eig = np.linalg.eigvalsh(p.T @ p / len(p)).clip(min=0)
    r = np.linalg.norm(p, axis=1)
    # The first distance in each row is zero from self. Use a fraction of
    # the remaining samples so descriptors permit different sample counts.
    distances = cdist(p, p).astype(np.float32)
    distances.sort(axis=1)
    columns = 1 + np.rint(NEIGHBORS * (len(p) - 2)).astype(int)
    profiles = distances[:, columns].astype(float)
    # Interquantile spans keep information about local patch size, extent
    # and isolation together before pooling across anchors.
    spans = profiles[:, -1:] - profiles[:, [0, 2, 5]]
    radial = np.quantile(r, LANDMARKS)
    curves = np.quantile(profiles, LANDMARKS, axis=0)
    spread = np.quantile(spans, LANDMARKS, axis=0)
    # Compare average absolute deviations in the same physical units.
    # Total weight by block is 1, 1, 2 and 1 respectively.
    axes = np.sqrt(eig)
    geometry = np.concatenate(
        [
            axes / axes.size,
            radial / radial.size,
            2 * curves.ravel() / curves.size,
            spread.ravel() / spread.size,
        ]
    )
    return {
        "radius": np.array([np.sqrt(eig.sum())]),
        "eigenvalues": eig,
        "geometry": geometry,
    }


def _rank(gallery, queries):
    """Distance ranking only. Column indices refer to the shuffled gallery."""
    d = cdist(queries, gallery, metric="cityblock")
    order = np.argsort(d, axis=1, kind="stable")
    return order, np.take_along_axis(d, order, axis=1)


def _score(ranking, sorted_distance):
    # Paired identity is introduced only here, after all ranks are final.
    n = len(ranking)
    ranks = (ranking == np.arange(n)[:, None]).argmax(axis=1) + 1
    return {
        "top1": float(np.mean(ranks == 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1 / ranks)),
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "ranks": ranks.tolist(),
        "top10": ranking[:, :10].tolist(),
        "distances": sorted_distance[:, :10].tolist(),
    }


def evaluate(sources, targets):
    """Rank every source for each target. Only scoring assumes aligned lists.

    top10[t] lists zero-based source indices for target t in nearest-first
    order. ranks[t] is one-based and computed from the full candidate list.
    """
    n = len(sources)
    if n != len(targets) or n == 0:
        raise ValueError("expected equally sized nonempty source and target lists")
    # Fix a single independent gallery permutation before extracting features.
    # Ties follow this order for every query. No one-to-one assignment.
    perm = np.random.default_rng(SEED).permutation(n)
    gallery = [describe(sources[i]) for i in perm]
    queries = [describe(t) for t in targets]
    methods = {}
    for name in gallery[0]:
        source = np.stack([s[name] for s in gallery])
        target = np.stack([t[name] for t in queries])
        order, dist = _rank(source, target)
        methods[name] = _score(perm[order], dist)
    return {
        "count": n,
        "gallery_order": perm.tolist(),
        "chance": {
            "top1": 1 / n,
            "top5": min(5, n) / n,
            "mrr": float(np.mean(1 / np.arange(1, n + 1))),
        },
        "methods": methods,
    }
