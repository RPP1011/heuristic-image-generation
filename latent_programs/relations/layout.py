"""Layout from relative center offsets, relative scales and spatial constraints."""

from copy import deepcopy
from graphlib import CycleError, TopologicalSorter

import numpy as np

# Axis and sign of center_i minus center_j. Image y increases downward.
_HARD = {"left": (0, -1), "right": (0, 1), "above": (1, -1), "below": (1, 1)}


def _separate(values, gaps):
    """Enforce directed minimum distances on one axis.

    For a DAG, sweeping forward gives a feasible solution moving right only.
    Sweeping backward yields a feasible solution moving left only. Their mean
    also satisfies every bound and shares displacement between endpoints.
    """
    graph = TopologicalSorter()
    incoming = [[] for _ in values]
    for a, b, gap in gaps:
        graph.add(b, a)
        incoming[b].append((a, gap))
    try:
        order = list(graph.static_order())
    except CycleError as error:
        raise ValueError("contradictory directional relations") from error
    lo, hi = values.copy(), values.copy()
    for b in order:
        for a, gap in incoming[b]:
            hi[b] = max(hi[b], hi[a] + gap)
    for b in reversed(order):
        for a, gap in incoming[b]:
            lo[a] = min(lo[a], lo[b] - gap)
    return (lo + hi) / 2


def _fit(prior, incidence, weights, targets):
    """Weighted graph least squares, anchored weakly to the initial layout."""
    lhs = incidence.T * weights
    return np.linalg.solve(
        lhs @ incidence + 0.08 * np.eye(len(prior)),
        lhs @ targets + 0.08 * prior,
    )


def solve(layers, edges):
    """Return a new list of layers in normalized square-canvas coordinates.

    Edge vectors are (dx, dy, log(long_i / long_j)), with center offsets
    measured in units of the mean long side. Hard directions take precedence
    over fitted geometry. 'beside' permits either horizontal orientation.
    Soft pairs may overlap up to 20% of the smaller box along one axis.
    A contradictory directional cycle raises ValueError.
    """
    result = deepcopy(layers)
    if not edges:
        return result
    n = len(layers)
    centers = np.array([layer["center"] for layer in layers], dtype=float)
    size = np.array([layer["size"] for layer in layers], dtype=float)
    if (
        not np.isfinite(size).all()
        or (size <= 0).any()
        or not np.isfinite(centers).all()
    ):
        raise ValueError("expected finite centers and positive sizes")
    incidence = np.zeros((len(edges), n))
    weights = np.array([e["weight"] for e in edges], dtype=float)
    vectors = np.array([e["vector"] for e in edges], dtype=float)
    if (
        (weights < 0).any()
        or not np.isfinite(weights).all()
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("expected finite vectors and finite nonnegative weights")
    for k, e in enumerate(edges):
        i, j = e["i"], e["j"]
        if not (0 <= i < n and 0 <= j < n and i != j):
            raise ValueError("expected distinct valid layer indices")
        incidence[k, i], incidence[k, j] = 1, -1

    # Work in units of a typical long side. Limit extreme predicted scales
    # so subjects remain visible when the group is fit back into the frame.
    old = size.max(axis=1)
    unit = np.median(old)
    logs = _fit(
        np.log(old / unit), incidence, weights, np.clip(vectors[:, 2], -1.5, 1.5)
    )
    lengths = np.exp(np.clip(logs, -0.75, 0.55))
    size *= (lengths / old)[:, None]
    prior = (centers - 0.5) / unit
    targets = np.clip(vectors[:, :2], -1.8, 1.8)
    gaps = [[], []]
    beside = set()
    linked = set()
    for k, e in enumerate(edges):
        i, j, hard = e["i"], e["j"], e.get("hard")
        pair = tuple(sorted((i, j)))
        scale = (lengths[i] + lengths[j]) / 2
        targets[k] *= scale
        if hard is None:
            if weights[k] > 0:
                linked.add(pair)
            continue
        if hard == "beside":
            axis = 0
            sign = np.sign(targets[k, 0]) or np.sign(prior[i, 0] - prior[j, 0]) or -1
            beside.add(pair)
        elif hard in _HARD:
            axis, sign = _HARD[hard]
        else:
            raise ValueError(f"unknown spatial constraint {hard!r}")
        gap = (size[i, axis] + size[j, axis]) / 2 + 0.05 * scale
        if hard != "beside":
            a, b = (i, j) if sign < 0 else (j, i)
            gaps[axis].append((a, b, gap))
        targets[k, axis] = sign * gap
        targets[k, 1 - axis] = np.clip(targets[k, 1 - axis], -0.2 * scale, 0.2 * scale)
        weights[k] = max(1.0, weights[k])

    coords = _fit(prior, incidence, weights, targets)
    for axis in range(2):
        coords[:, axis] = _separate(coords[:, axis], gaps[axis])

    # Pick the least expensive separation axis for each pair. Ordering new
    # constraints by the current positions (then index) prevents new cycles.
    for i in range(n):
        for j in range(i + 1, n):
            gap = (size[i] + size[j]) / 2
            if (i, j) in linked and (i, j) not in beside:
                gap -= 0.2 * np.minimum(size[i], size[j])
            else:
                gap += 0.025 * (lengths[i] + lengths[j])
            cost = gap - abs(coords[i] - coords[j])
            axis = 0 if (i, j) in beside else int(cost.argmin())
            a, b = (i, j) if coords[i, axis] <= coords[j, axis] else (j, i)
            gaps[axis].append((a, b, gap[axis]))
    for axis in range(2):
        coords[:, axis] = _separate(coords[:, axis], gaps[axis])

    lo = (coords - size / 2).min(axis=0)
    hi = (coords + size / 2).max(axis=0)
    zoom = 0.9 / (hi - lo).max()
    centers = (coords - (hi + lo) / 2) * zoom + 0.5
    for layer, xy, wh in zip(result, centers, size * zoom, strict=True):
        layer.update(center=xy.tolist(), size=wh.tolist())
    return result
