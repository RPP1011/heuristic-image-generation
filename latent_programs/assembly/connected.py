"""Resample learned densities near touching range boxes, keeping each address."""

import numpy as np
from scipy.spatial import cKDTree

from .local import draw, order
from .part_words import HALF_EXTENTS
from .range_program import decode as original
from .range_program import frame
from .range_words import unpack


def _proposals(model, record, n):
    center, half = frame(record)
    levels = np.abs(half[:, None] - HALF_EXTENTS).argmin(1)
    axes = order(np.r_[center, levels])
    # A slightly flatter distribution reaches low-density interfaces.
    local = np.empty((n, 3))
    local[:, axes] = draw(model.bank[record[-1]], n, 3)
    return center + local * half


def decode(model, raw, *, contact=True):
    """Retain the exact counts and boxes in the original decoder."""
    records, _ = unpack(raw)
    xyz, ids = original(model, raw)
    centers, extents = map(np.stack, zip(*(frame(r) for r in records)))
    boxes = np.abs(centers[:, None] - centers) - extents[:, None] - extents
    close = np.linalg.norm(np.maximum(0, boxes), axis=2) <= 1 / 16
    groups = [xyz[ids == i] for i in range(5)]
    trees = [cKDTree(p) for p in groups]
    result = xyz.copy()
    for i, cloud in enumerate(groups):
        if len(cloud) < 10:
            continue
        nearest = trees[i].query(cloud, k=2)[0][:, 1]
        # Reserve the existing closest pair across each prospective interface.
        protected = np.zeros(len(cloud), bool)
        neighbors = []
        for j in range(5):
            if i == j or not close[i, j]:
                continue
            d = trees[j].query(cloud)[0]
            protected[d.argmin()] = True
            if contact and d.min() > 0.055:
                neighbors.append(j)
        isolated = np.flatnonzero((nearest > 0.105) & ~protected)
        if not neighbors and not len(isolated):
            continue
        candidates = _proposals(
            model, records[i], max(256, (8 if neighbors else 4) * len(cloud))
        )
        # Do not rely on isolated samples that may themselves be
        # removed. Require two nearby points on the originating side.
        support = np.ones(len(cloud), dtype=bool)
        support[isolated] = False
        if support.sum() < 2:
            continue
        own = cKDTree(cloud[support]).query(candidates, k=2)[0]
        add = []
        used = np.zeros(len(candidates), bool)
        for j in neighbors:
            # A candidate must have support on both sides. Retain a few
            # samples so a single accidental point does not define contact.
            gap = trees[j].query(candidates)[0]
            distance = np.maximum(gap, own[:, 1])
            eligible = np.flatnonzero(distance <= 0.095)
            priority = distance[eligible] + 0.2 * own[eligible, 0]
            taken = 0
            for k in eligible[np.argsort(priority, kind="stable")]:
                if taken == 4:
                    break
                if (
                    add
                    and np.linalg.norm(np.array(add) - candidates[k], axis=1).min()
                    < 0.025
                ):
                    continue
                add.append(candidates[k])
                used[k] = True
                taken += 1
        # Redistribute isolated draws into moderately spaced locations.
        if len(add) < len(isolated):
            fill = np.flatnonzero(~used & (own[:, 0] > 0.025) & (own[:, 1] < 0.08))
            n_fill = min(len(fill), len(isolated) - len(add))
            if n_fill:
                # Stratify across the candidate list to avoid favoring the
                # first cells of the cumulative density.
                slots = ((np.arange(n_fill) + 0.5) * len(fill) / n_fill).astype(int)
                add.extend(candidates[fill[slots]])
        if add:
            crowded = np.argsort(np.where(protected, np.inf, nearest))
            crowded = crowded[(nearest[crowded] < 0.025) & ~protected[crowded]]
            replace = np.r_[isolated, crowded][
                : min(len(add), max(1, len(cloud) // 20))
            ]
            result[np.flatnonzero(ids == i)[replace]] = np.asarray(add)[: len(replace)]
    return result, ids
