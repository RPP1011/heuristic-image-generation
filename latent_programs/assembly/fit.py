"""Fit the frozen vocabulary from one training shard on CPU. No label reads."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.distance import cdist

from .fetch import ROOT, get
from .observe import K, N, P, fields


def regions(data, kind):
    # Split blocks of 4^3 fine cells by variation across training identities.
    n = N // 4
    xyz = np.indices((n, n, n)).reshape(3, -1).T
    chunks = data.reshape(-1, n, 4, n, 4, n, 4).mean((2, 4, 6))
    signals = chunks.reshape(len(data), -1).T.astype(float)
    signals -= signals.mean(1, keepdims=True)
    signals /= np.maximum(1e-6, np.linalg.norm(signals, axis=1, keepdims=True))
    similarity = signals @ signals.T
    nodes = [np.arange(len(xyz))]
    for i in range(P - 1):
        ids = nodes[i]
        pos = xyz[ids]
        if kind == "learned":
            dist = cdist(pos, pos, "sqeuclidean")
            affinity = (
                0.06 + np.maximum(similarity[np.ix_(ids, ids)], 0) ** 2
            ) * np.exp(-dist / 18)
            laplace = np.diag(affinity.sum(1)) - affinity
            _, vectors = np.linalg.eigh(laplace)
            key = vectors[:, 1]
            key *= 1 if key[np.argmax(abs(key))] >= 0 else -1
        elif kind == "grid":
            key = pos[:, np.ptp(pos, axis=0).argmax()]
        else:
            raise ValueError(kind)
        nodes.extend(np.split(ids[np.argsort(key, kind="stable")], 2))
    labels = np.empty(len(xyz), np.uint8)
    for i, node in enumerate(nodes[-P:]):
        labels[node] = i
    dense = labels.reshape(n, n, n)
    return np.repeat(
        np.repeat(np.repeat(dense, 4, axis=0), 4, axis=1), 4, axis=2
    ).ravel()


def cluster(x, seed):
    """Deterministic farthest-point seeding, Lloyd updates and byte-level assignment."""
    norm = np.sum(x * x, axis=1)
    centers = [x[seed % len(x)]]
    best = np.full(len(x), np.inf)
    for _ in range(K - 1):
        best = np.minimum(best, np.sum((x - centers[-1]) ** 2, axis=1))
        centers.append(x[best.argmax()])
    centers = np.stack(centers)
    for _ in range(12):
        dist = norm[:, None] + np.sum(centers**2, axis=1) - 2 * (x @ centers.T)
        labels = dist.argmin(1)
        new = np.stack(
            [
                x[labels == j].mean(0) if np.any(labels == j) else centers[j]
                for j in range(K)
            ]
        )
        if np.array_equal(centers, new):
            break
        centers = new
    packed = np.rint(centers * 255).clip(0, 255).astype(np.uint8)
    f = packed.astype("f") / 255.0
    ids = (np.sum(f * f, axis=1) - 2 * x @ f.T).argmin(1).astype(np.uint8)
    return packed, ids


def train(points):
    x = np.stack([fields(p) for p in points])
    out = {}
    for kind in ("grid", "learned"):
        g = regions(x, kind)
        print(kind, "partition", flush=True)
        items = [
            cluster(np.ascontiguousarray(x[:, g == i]), 113 * i + 41) for i in range(P)
        ]
        out[kind + "_map"] = g
        out[kind + "_bank"] = np.stack([r[0] for r in items])
        out[kind + "_index"] = np.stack([r[1] for r in items], axis=1)
    # Same-length dense linear alternative, coefficients quantized to 32 levels.
    avg = x.mean(0)
    x -= avg
    _, u = np.linalg.eigh(x @ x.T)
    v = u[:, -P:].T @ x
    v /= np.maximum(np.linalg.norm(v, axis=1)[:, None], 1e-7)
    scale = np.maximum(np.max(abs(v), axis=1), 1e-8) / 127
    basis = np.rint(v / scale[:, None]).astype(np.int8)
    latent = x @ (basis.astype("f") * scale[:, None]).T
    low, high = latent.min(0), latent.max(0)
    step = np.maximum((high - low) / (K - 1), 1e-6)
    out.update(
        mean=np.rint(avg * 255).astype(np.uint8),
        basis=basis,
        scale=scale,
        low=low,
        step=step,
        linear_index=np.rint((latent - low) / step).astype(np.uint8),
    )
    return out


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "train0.h5"
    if (
        get(path.name)
        != json.loads(Path("assembly/hashes.json").read_text())[path.name]
    ):
        raise ValueError("unexpected train shard")
    with h5py.File(path) as h:
        data = h["data"][:]
    print(data.shape, flush=True)
    out = train(data)
    dest = Path("run/assembly.npz")
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest, **out)
    print(
        dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True
    )
