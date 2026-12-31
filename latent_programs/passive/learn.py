"""Build a binary tree of surface regions by accumulated rigid registration loss."""

import heapq
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path("cache/passive")
DEV = ("kuka", "a1")
HELD = ("panda", "xarm", "aliengo", "laikago", "cheetah", "vision")
LEAVES = 96
THRESHOLD = 0.012


def load_tracks(name):
    with np.load(ROOT / f"{name}_tracks.npz") as data:
        mm = np.concatenate([data["mm"][None], data["delta"]])
    return np.cumsum(mm, axis=0) / 1000.0


def tiles(x, k):
    far = np.full(len(x), np.inf)
    labels = np.zeros(len(x), int)
    for i in range(k):
        dist = ((x - x[far.argmax()]) ** 2).sum(1)
        labels[dist < far] = i
        far = np.minimum(far, dist)
    return labels


def neighbors(x, labels):
    # Adjacent patches share at least one local nearest-neighbor edge.
    adjacency = {i: set() for i in range(int(labels.max()) + 1)}
    near = cKDTree(x).query(x, k=min(16, len(x)))[1]
    for i, j in np.unique(
        np.stack([labels.repeat(near.shape[1]), labels[near].ravel()], 1), axis=0
    ):
        if i != j:
            adjacency[i].add(j)
            adjacency[j].add(i)
    # Connect disconnected surfaces so the size-matched controls can always merge.
    centers = np.array([x[labels == i].mean(0) for i in adjacency])
    seen = {0}
    while len(seen) < len(centers):
        options = [
            (np.linalg.norm(centers[i] - centers[j]), i, j)
            for i in seen
            for j in adjacency
            if j not in seen
        ]
        _, i, j = min(options)
        adjacency[i].add(j)
        adjacency[j].add(i)
        seen.add(j)
    return adjacency


def rigid(x, y):
    u, _, v = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    r = (u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v).T
    return r, y.mean(0) - r @ x.mean(0)


def loss(tracks, idx, mode):
    x = tracks[0, idx]
    if mode == "space":
        return ((x - x.mean(0)) ** 2).sum()
    y = tracks[1:, idx]
    if mode == "offset":
        delta = y - x
        return ((delta - delta.mean(1, keepdims=True)) ** 2).sum() / len(y)
    a = x - x.mean(0)
    b = y - y.mean(1, keepdims=True)
    cross = a.T @ b
    s = np.linalg.svd(cross, compute_uv=False)
    s[:, 2] *= np.sign(np.linalg.det(cross))
    return max(0.0, (a * a).sum() + ((b * b).sum((1, 2)) - 2 * s.sum(1)).mean())


def merge(tracks, labels, graph, mode="rigid", count=None, threshold=THRESHOLD):
    adj = {i: set(v) for i, v in graph.items()}
    groups = {i: np.flatnonzero(labels == i) for i in adj}
    costs = {i: loss(tracks, v, mode) for i, v in groups.items()}
    q = []
    log = []

    def offer(i, j):
        if i > j:
            i, j = j, i
        total = loss(tracks, np.r_[groups[i], groups[j]], mode)
        delta = max(0.0, total - costs[i] - costs[j])
        scale = 1 / len(groups[i]) + 1 / len(groups[j])
        # RMS mismatch between motions. Spatial control uses Ward's criterion.
        score = delta if mode == "space" else np.sqrt(delta * scale)
        heapq.heappush(q, (score, i, j, total))

    for i, touching in adj.items():
        for j in touching:
            if j > i:
                offer(i, j)
    while len(groups) > (count or 1) and q:
        score, i, j, total = heapq.heappop(q)
        if i not in adj or j not in adj:
            continue
        if count is None and score > threshold:
            break
        t = len(graph) + len(log)
        groups[t] = np.r_[groups.pop(i), groups.pop(j)]
        log.append([i, j, t, len(groups[t]), score])
        costs[t] = total
        adj[t] = (adj.pop(i) | adj.pop(j)) - {i, j}
        for h in adj[t]:
            adj[h] -= {i, j}
            adj[h].add(t)
            offer(h, t)
    out = np.zeros(len(labels), np.uint8)
    for g, idx in enumerate(groups.values()):
        out[idx] = g
    return out, np.array(log, float).reshape(-1, 5), np.array(list(groups), int)


def encode(tracks, labels):
    codes = []
    for i in np.unique(labels):
        mask = labels == i
        r, t = rigid(tracks[1, mask], tracks[0, mask])
        codes.append(
            np.rint(
                np.r_[10 * Rotation.from_matrix(r).as_rotvec(degrees=True), t * 1000]
            )
        )
    return np.array(codes, dtype="<i2")


def fit(name):
    tracks = load_tracks(name)
    x = tracks[0]
    labels = tiles(x, LEAVES)
    adj = neighbors(x, labels)
    part, log, roots = merge(tracks, labels, adj)
    count = len(roots)
    model = {
        "log": log,
        "roots": roots,
        "part": part,
        "local": labels.astype(np.uint8),
        "mm": np.rint(x * 1000).astype("<i2"),
    }
    for method in ("space", "offset", "recent"):
        clip = tracks[:2] if method == "recent" else tracks
        model[method] = merge(clip, labels, adj, method, count)[0]
    for method in ("part", "local", "space", "offset", "recent"):
        model[method + "_codes"] = encode(tracks, model[method])
    Path("run").mkdir(exist_ok=True)
    np.savez_compressed(f"run/passive_{name}.npz", **model)
    print(name, count, np.bincount(part), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(fit, sys.argv[1:] or DEV))
