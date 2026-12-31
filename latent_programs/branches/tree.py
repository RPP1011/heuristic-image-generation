"""Merge adjacent sets of cells using evidence along their shared boundary."""

from heapq import heapify, heappop, heappush

import numpy as np

from branches.affinity import costs


def group(grid, book, params, mode="full"):
    """Create a binary tree without object names, presegmented regions or masks."""
    h, w = grid.shape[:2]
    n = h * w
    u, v, d = costs(grid, book, params, mode)
    return merge_edges(n, u, v, d)


def merge_edges(n, u, v, d):
    """Agglomerate a connected cell graph with caller-supplied seam costs."""
    adj = [{} for _ in range(n)]
    sizes = [1] * n
    heap = []

    def entry(a, b, total, length):
        # Weight by effective area to avoid absorbing a whole photo by chaining.
        m, t = sizes[a], sizes[b]
        return ((total / length + 0.01) * (m * t / (m + t)) ** 0.5, m + t, a, b)

    for i, j, cost in zip(u.tolist(), v.tolist(), d.tolist()):
        adj[i][j] = adj[j][i] = (cost, 1)
        heap.append(entry(i, j, cost, 1))
    heapify(heap)
    children = []
    for parent in range(n, 2 * n - 1):
        while True:
            _, size, a, b = heappop(heap)
            if adj[a] is not None and adj[b] is not None:
                break
        children.append((a, b))
        sizes.append(size)
        merged = adj[a]
        merged.pop(b)
        adj[b].pop(a)
        for k, (value, length) in adj[b].items():
            adj[k].pop(b)
            old, count = merged.get(k, (0, 0))
            merged[k] = (old + value, count + length)
        adj[a] = adj[b] = None
        adj.append(merged)
        for k, pair in merged.items():
            adj[k].pop(a, None)
            adj[k][parent] = pair
            heappush(heap, entry(k, parent, *pair))
    return np.asarray(children, dtype=np.int32).reshape(-1, 2)


def index(children):
    n = len(children) + 1
    area = [1] * n
    parents = np.full(2 * n - 1, -1, np.int32)
    parents[children] = np.arange(n, 2 * n - 1)[:, None]
    for a, b in children.tolist():
        area.append(area[a] + area[b])
    return parents, np.array(area)


def select(children, nodes):
    n = len(children) + 1
    pending = list(nodes)
    cells = np.zeros(n, bool)
    while pending:
        i = pending.pop()
        if i < n:
            cells[i] = True
        else:
            pending.extend(children[i - n])
    return cells


def at_area(parents, area, leaf, budget):
    """Select the ancestor closest in log area to the requested cell count."""
    a = leaf
    while parents[a] >= 0 and area[parents[a]] <= budget:
        a = parents[a]
    if parents[a] >= 0 and area[a] * area[parents[a]] < budget**2:
        a = parents[a]
    return int(a)
