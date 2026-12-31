"""Two label-free grouping baselines. Leaves are row-major latent cells."""

from heapq import heapify, heappop, heappush

import numpy as np


def _grid(grid):
    a = np.asarray(grid)
    if a.ndim != 3 or a.shape[2] != 5 or not a.size:
        raise ValueError("expected a nonempty H x W x 5 grid")
    return a


def fixed(grid):
    """Bisect the longer side, splitting columns first on ties. Ignore all values."""
    h, w = _grid(grid).shape[:2]
    n = h * w
    children = []

    def split(y, x, height, width):
        if height == width == 1:
            return y * w + x
        if width >= height:
            half = width // 2
            left = split(y, x, height, half)
            right = split(y, x + half, height, width - half)
        else:
            half = height // 2
            left = split(y, x, half, width)
            right = split(y + half, x, height - half, width)
        children.append((left, right))
        return n + len(children) - 1

    split(0, 0, h, w)
    return np.asarray(children, dtype=np.int32).reshape(-1, 2)


def ward(grid):
    """Greedily minimize the increase in within-region RGB squared error.

    Restrict each merge to regions sharing a cell edge. Equal costs prefer
    smaller combined areas, then the lower pair of node IDs. Each row t
    contains the children of node N + t. No pattern or gain information enters.
    """
    a = _grid(grid)
    h, w = a.shape[:2]
    n = h * w
    rgb = a[..., :3].reshape(n, 3)
    if not np.isfinite(rgb).all():
        raise ValueError("RGB must be finite")
    # Accumulate sums in Python scalars to avoid overflow of packed 5-bit RGB.
    sums = rgb.tolist()
    sizes = [1] * n
    neighbours = [set() for _ in range(n)]
    heap = []

    def edge(i, j):
        # m*n/(m+n) * squared distance between the two RGB means.
        m, p = sizes[i], sizes[j]
        r, g, b = sums[i]
        x, y, z = sums[j]
        dr, dg, db = p * r - m * x, p * g - m * y, p * b - m * z
        cost = (dr * dr + dg * dg + db * db) / (m * p * (m + p))
        return cost, m + p, i, j

    for j in range(n):
        if j % w:
            neighbours[j].add(j - 1)
            neighbours[j - 1].add(j)
            heap.append(edge(j - 1, j))
        if j >= w:
            neighbours[j].add(j - w)
            neighbours[j - w].add(j)
            heap.append(edge(j - w, j))
    heapify(heap)
    children = []
    for parent in range(n, 2 * n - 1):
        # Costs between unchanged neighbours remain valid. Retire stale
        # entries lazily when either endpoint has already been merged.
        # The region adjacency graph is planar (fewer than 3 edges per
        # region on average when counting each edge once). Rebuild when
        # more than half the heap is guaranteed to be stale.
        if len(heap) > 6 * (2 * n - 1 - parent):
            heap = [
                e
                for e in heap
                if neighbours[e[2]] is not None and neighbours[e[3]] is not None
            ]
            heapify(heap)
        while True:
            _, size, i, j = heappop(heap)
            if neighbours[i] is not None and neighbours[j] is not None:
                break
        children.append((i, j))
        sizes.append(size)
        r, g, b = sums[i]
        x, y, z = sums[j]
        sums.append((r + x, g + y, b + z))
        adjacent = neighbours[i] | neighbours[j]
        adjacent.remove(i)
        adjacent.remove(j)
        neighbours[i] = neighbours[j] = None
        neighbours.append(adjacent)
        for other in adjacent:
            links = neighbours[other]
            links.discard(i)
            links.discard(j)
            links.add(parent)
            heappush(heap, edge(other, parent))
    return np.asarray(children, dtype=np.int32).reshape(-1, 2)
