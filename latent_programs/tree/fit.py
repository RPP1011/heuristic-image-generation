"""Infer a directed forest of nested rigid movements from anonymous depth probes."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from joints.infer import nn, pack, seeds, solve, unpack

ROOT = Path("cache/tree")
DEV = ("kuka", "a1")
HELD = ("panda", "xarm", "aliengo", "laikago", "cheetah", "vision")


def cloud(depth, poses, focal):
    # TinyRenderer projects to integer columns and flips row n-1-v.
    v, y, x = np.nonzero(depth)
    n = depth.shape[-1]
    z = depth[v, y, x] / 1000
    local = (
        np.column_stack(
            [(x - n / 2) / focal, (n / 2 - 1 - y) / focal, -np.ones_like(z)]
        )
        * z[:, None]
    )
    xyz = np.einsum("nij,nj->ni", poses[v, :3, :3], local) + poses[v, :3, 3]
    rng = np.random.default_rng(452)
    order = rng.permutation(len(xyz))
    _, keep = np.unique(
        np.rint(xyz[order] * 160).astype(int), axis=0, return_index=True
    )
    idx = order[rng.permutation(keep)[:16384]]
    return np.round(xyz[idx], 3), np.stack([v[idx], y[idx], x[idx]]).astype("uint8")


def fingerprint(x):
    return hashlib.sha256(np.rint(x * 1000).astype("<i4").tobytes()).hexdigest()


def identify(x, y, maps, reverse):
    a = seeds(x, y, maps)
    b = seeds(y, x, reverse)
    candidates = solve(x[a], y[b])
    costs = np.array([row[0] for row in candidates])
    best = 0 if costs[0] <= costs.min() + 0.0005 else int(costs.argmin())
    code = pack(*candidates[best][1:3])
    r, t = unpack(code)
    stay = nn(y, x)
    move = nn(y, x @ r.T + t)
    vote = a | ((move + 0.004 < stay) & (move < 0.025))
    neighbors = cKDTree(x).query(x, k=12)[1]
    active = vote[neighbors].mean(1) >= 0.5
    return code, active, costs, best


def forest(raw):
    sizes = raw.sum(axis=1)
    overlap = (raw.astype(float) @ raw.T) / np.maximum(1, sizes[:, None])
    parent = np.full(len(raw), -1)
    masks = raw.copy()
    for i in np.argsort(sizes):
        possible = np.flatnonzero((sizes > sizes[i]) & (overlap[i] >= 0.6))
        if len(possible):
            j = possible[sizes[possible].argmin()]
            parent[i] = j
            masks[j] |= masks[i]
    return parent, masks, overlap


def fit(name):
    with np.load(ROOT / f"{name}_sensor.npz") as data:
        poses, depth, focal = data["poses"], data["depth"], float(data["focal"])

    def cameras(d):
        return [(p, focal, z) for p, z in zip(poses, d, strict=True)]

    x, _ = cloud(depth[0], poses, focal)
    jobs = [
        identify(x, cloud(d, poses, focal)[0], cameras(d), cameras(depth[0]))
        for d in depth[1:]
    ]
    codes, raw, _, choice = zip(*jobs, strict=True)
    raw = np.stack(raw)
    costs = np.full((len(raw), 9), np.inf)
    for i, row in enumerate(jobs):
        costs[i, : len(row[2])] = row[2]
    parent, masks, overlap = forest(raw)
    Path("run").mkdir(exist_ok=True)
    np.savez_compressed(
        f"run/tree_{name}_fit.npz",
        digest=fingerprint(x),
        codes=codes,
        raw=raw,
        masks=masks,
        parent=parent,
        overlap=overlap,
        costs=costs,
        choice=choice,
    )
    print(name, len(x), parent, codes, raw.sum(1), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as workers:
        list(workers.map(fit, sys.argv[1:] or DEV))
