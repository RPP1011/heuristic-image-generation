"""Resolve shape fidelity and contact using a family of local signed margins."""

import numpy as np
from scipy.ndimage import label

from . import band, mesh
from .distance import surface


def pieces(model, regressor, records, sub, method):
    if method in ("old", "band", "half"):
        fn = {"old": mesh.field, "band": band.field, "half": band.half}[method]
        return [fn(model, r, sub) for r in records], {}
    if method == "density_repair":
        return repair(
            records, [mesh.density(model, r, sub) for r in records], sub, density=True
        )
    mode = method if method in ("constant", "global", "affine") else "constant"
    dense, info = zip(
        *(regressor.predict(r, sub, mode=mode) for r in records), strict=True
    )
    if method in ("constant", "global", "affine"):
        samples, levels = zip(*(surface(x, -0.15) for x in dense), strict=True)
        return samples, {"scores": list(info), "levels": list(levels)}
    if method == "repair":
        samples, trace = repair(records, dense, sub)
        return samples, {"scores": list(info), **trace}
    if method != "joined":
        raise ValueError("unknown surface")
    # Warm-start at the validation cutoff. Widen only when a component
    # separates. Prefer the smallest relaxation that reaches the fewest groups.
    samples, trace = join(records, dense, sub)
    return samples, {"scores": list(info), **trace}


def boxes(records, sub):
    return [
        tuple(slice(a * sub, (b + 1) * sub) for a, b in zip(r[:3], r[3:6], strict=True))
        for r in records
    ]


def _level(x, level, density):
    if not density:
        return surface(x, level)
    threshold = level + 0.65
    return np.minimum(2 * mesh.LEVEL, x * (mesh.LEVEL / threshold)), threshold


def join(records, fields, sub, *, density=False):
    # Binary search would assume monotonicity. New islands can appear as
    # the level falls, so enumerate a small, fixed set of choices.
    bounds = boxes(records, sub)
    lo = records[:, :3].min(0) * sub
    hi = (records[:, 3:6].max(0) + 1) * sub
    active = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    occupied = np.zeros((32 * sub,) * 3, bool)
    options = []
    best = None
    for threshold in (-0.15, -0.23, -0.32, -0.44, -0.58):
        grids, levels = zip(
            *(_level(x, threshold, density) for x in fields), strict=True
        )
        occupied.fill(False)
        for region, g in zip(bounds, grids, strict=True):
            occupied[region] |= g > mesh.LEVEL
        count = int(label(occupied[active])[1])
        options.append([threshold + (0.65 if density else 0), count])
        if best is None or count < best[0]:
            best = (count, grids, levels)
        if count == 1:
            break
    return best[1], {"options": options, "levels": list(best[2])}


def repair(records, fields, sub, *, density=False):
    """Keep the narrow field except near shortest supported paths between islands."""
    from scipy.ndimage import binary_dilation
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    wide, trace = join(records, fields, sub, density=density)
    initial = [_level(x, -0.15, density)[0] for x in fields]
    trace.update(paths=[], added=0)
    if len(trace["options"]) == 1:
        return initial, trace
    bounds = boxes(records, sub)
    free = np.zeros((32 * sub,) * 3, bool)
    valid = np.zeros_like(free)
    for sl, a, b in zip(bounds, initial, wide, strict=True):
        free[sl] |= a > mesh.LEVEL
        valid[sl] |= b > mesh.LEVEL
    groups, n = label(free)
    # Contract each narrow connected component to one vertex. Every other
    # vertex is an available cell of the relaxed field. Edge costs count steps.
    nodes = groups.astype(int) - 1
    extra = valid & ~free
    nodes[extra] = n + np.arange(extra.sum())
    edge = []
    for axis in range(3):
        u = np.moveaxis(nodes, axis, 0)
        a, b = u[1:], u[:-1]
        keep = (a >= 0) & (b >= 0) & (a != b)
        edge.append(np.stack([a[keep], b[keep]]))
    x, y = np.hstack(edge)
    graph = csr_matrix((np.ones(len(x)), (x, y)), shape=(n + extra.sum(),) * 2)
    graph.data[:] = 1
    # A single shortest-path tree per reachable cluster avoids order-dependent
    # changes to the voxel costs. Process the largest original island first.
    joined = set()
    path = np.zeros(graph.shape[0], bool)
    for root in np.argsort(-np.bincount(groups[free])[1:], kind="stable"):
        if root in joined:
            continue
        dist, pred = dijkstra(
            graph, directed=False, indices=root, return_predecessors=True
        )
        for end in np.flatnonzero(np.isfinite(dist[:n])):
            joined.add(end)
            if end == root:
                continue
            trace["paths"].append([int(root), int(end), int(dist[end])])
            here = end
            while here != root and not path[here]:
                if here >= n:
                    path[here] = True
                here = pred[here]
    extend = np.zeros_like(valid)
    extend[extra] = path[n:]
    extend = (
        binary_dilation(extend, iterations=max(1, round(sub * 0.5))) & valid & ~free
    )
    trace["added"] = int(extend.sum())
    grids = [
        np.where(extend[sl], b, a)
        for sl, a, b in zip(bounds, initial, wide, strict=True)
    ]
    return grids, trace
