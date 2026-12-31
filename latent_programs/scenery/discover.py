"""Fit discrete visual contexts using only image codes and the split IDs."""

from pathlib import Path

import numpy as np

from codec import heldout
from scenery.extract import ROOT

BOOK = Path("run/scene_contexts.npz")
KINDS = ("color", "texture", "bag", "spatial")


def describe(grid, book):
    """Summarize nonoverlapping 16x16 pixel tiles. No location in the descriptors."""
    n = len(grid)
    tiles = (
        grid.reshape(n, 8, 4, 8, 4, 5).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 4, 4, 5)
    )
    rgb = tiles[..., :3].astype(np.float32)
    avg = rgb.mean((1, 2))
    light = rgb.mean(-1)
    # Quantized detail orientation derives from the prototype itself, not its ID.
    atoms = book.reshape(-1, 4, 4)
    dx = np.abs(np.diff(atoms, axis=2)).mean((1, 2))
    dy = np.abs(np.diff(atoms, axis=1)).mean((1, 2))
    gain = tiles[..., 4].astype(np.float32)
    channels = [
        avg.mean(1),
        avg[:, 0] - avg[:, 1],
        avg[:, 1] - avg[:, 2],
        light.std((1, 2)),
        np.abs(np.diff(light, axis=1)).mean((1, 2)),
        np.abs(np.diff(light, axis=2)).mean((1, 2)),
        gain.mean((1, 2)),
        gain.std((1, 2)),
        ((dx - dy)[tiles[..., 3]] * gain).mean((1, 2)),
    ]
    return np.stack(channels, axis=-1).reshape(n, 64, -1)


def nearest(x, c):
    dist = (x * x).sum(1)[:, None] + (c * c).sum(1)[None, :] - 2 * (x @ c.T)
    return dist.argmin(1)


def cluster(x, k, seed, rounds=20):
    """Seed by squared distance, then alternate assignment and centroid updates."""
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    cost = np.full(len(x), np.inf)
    while len(centers) < k:
        cost = np.minimum(cost, ((x - centers[-1]) ** 2).sum(1))
        if cost.sum() == 0:
            raise ValueError("not enough distinct samples")
        centers.append(x[rng.choice(len(x), p=cost / cost.sum())])
    centers = np.stack(centers)
    prev = None
    for _ in range(rounds):
        ids = nearest(x, centers)
        if np.array_equal(prev, ids):
            break
        prev = ids
        for j in range(k):
            keep = ids == j
            if keep.any():
                centers[j] = x[keep].mean(0)
    return centers


def histogram(labels, k=48, spatial=False):
    """Hellinger representation of visual occurrences, optionally split into 4 quadrants."""
    z = labels.reshape(-1, 8, 8)
    if spatial:
        z = z.reshape(-1, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4)
    z = z.reshape(-1, 16 if spatial else 64)
    bins = z + np.arange(len(z))[:, None] * k
    counts = np.bincount(bins.ravel(), minlength=len(z) * k)
    return np.sqrt(counts.astype("f").reshape(len(labels), -1) / 64)


def features(desc, weights, mode):
    dims = {"color": slice(0, 3), "texture": slice(3, None), "bag": slice(None)}[mode]
    z = ((desc - weights["mean"]) / weights["sd"]).clip(-4, 4)[..., dims]
    return np.ascontiguousarray(z.reshape(-1, z.shape[-1]))


def discover(ids, desc):
    test = heldout(ids)
    train = desc[~test].reshape(-1, desc.shape[-1])
    weights = {
        "mean": train.mean(0, dtype=float).astype("f"),
        "sd": np.maximum(1.0e-4, train.std(0, dtype=float)).astype("f"),
    }
    rng = np.random.default_rng(8017)
    chosen = rng.choice(len(train), 50000, replace=False)
    assignments = {}
    for kind in ("color", "texture", "bag"):
        x = features(desc, weights, kind)
        sample = x.reshape(len(ids), 64, -1)[~test].reshape(-1, x.shape[-1])[chosen]
        dictionary = cluster(sample, 48, 9017)
        weights[kind + "_tile"] = dictionary
        labels = np.concatenate(
            [nearest(x[i : i + 32768], dictionary) for i in range(0, len(x), 32768)]
        ).reshape(-1, 64)
        bag = histogram(labels)
        populations = {kind: bag}
        if kind == "bag":
            populations["spatial"] = np.hstack((bag, histogram(labels, spatial=True)))
        for name, values in populations.items():
            centers = cluster(values[~test], 24, 4105)
            weights[name + "_scene"] = centers
            assignments[name] = nearest(values, centers)
            print(name, np.bincount(assignments[name][test]), flush=True)
            if name == "spatial":
                scrambled = rng.permuted(labels, axis=1)
                control = np.hstack((bag, histogram(scrambled, spatial=True)))
                assignments["shuffled"] = nearest(control, centers)
                assignments["motifs"] = labels
    return weights, assignments


if __name__ == "__main__":
    with np.load(ROOT / "samples.npz") as data:
        ids = data["ids"]
        grids = data["grids"]
    book = np.load("run/book.npy")
    d = np.concatenate(
        [describe(grids[i : i + 256], book) for i in range(0, len(ids), 256)]
    )
    weights, assignments = discover(ids, d)
    np.savez_compressed(BOOK, **weights)
    np.savez_compressed(ROOT / "assignments.npz", ids=ids, **assignments)
