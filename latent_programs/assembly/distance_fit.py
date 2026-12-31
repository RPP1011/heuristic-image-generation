"""Fit a quantized truncated distance field to the observed local part samples."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .fetch import ROOT, get
from .local import FILE, SIDE, K, order
from .observe import raster
from .rotate_data import shell
from .split_parts import divide

DEST = Path("run/assembly_distance.npz")
LATTICE = (np.indices((SIDE,) * 3).reshape(3, -1).T + 0.5) / SIDE
RADIUS = 0.78
TRUNCATION = 1.5
RIDGE = 8.0
SCALE = 64


def target(cells, perm):
    """Clipped signed margin to the nearest visible cell center."""
    local = cells[:, perm].astype(float)
    local -= local.min(0)
    width = local.max(0) + 1
    dist = cKDTree(local + 0.5).query(LATTICE * width)[0]
    return np.log2(width), np.clip(RADIUS - dist, -TRUNCATION, TRUNCATION)


def process(job):
    points, words = job
    obs = shell(points)
    labels, _ = divide(obs)
    cells = raster(obs)
    return [target(cells[labels == k], order(w)) for k, w in enumerate(words)]


def regress(widths, values):
    # Fit slopes around the exact mean. Replay stores centers in eighths of an octave.
    center = np.rint(8 * widths.mean(0)).astype(np.int8)
    x = widths - center / 8
    x = x - x.mean(0)
    bias = values.mean(0)
    beta = np.linalg.solve(x.T @ x + RIDGE * np.eye(3), x.T @ (values - bias))
    return center, np.rint(np.vstack((bias, beta)) * SCALE).clip(-127, 127).astype(
        np.int8
    )


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    if (
        get("train0.h5")
        != json.loads(Path("assembly/hashes.json").read_text())["train0.h5"]
    ):
        raise ValueError("training shard changed")
    if (
        hashlib.sha256(FILE.read_bytes()).hexdigest()
        != "6b11d0222dd2127e4fe1be87a3d5ac7f22062c5921537f6e187bd2e8453a0751"
    ):
        raise ValueError("unexpected source dictionary")
    with h5py.File(ROOT / "train0.h5") as f:
        source = f["data"][:]
    with np.load(FILE) as w:
        words = w["programs"]
    print("objects", len(source), flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [
            v
            for group in pool.map(process, zip(source, words, strict=True), chunksize=8)
            for v in group
        ]
    sizes, fields = map(np.stack, zip(*rows, strict=True))
    ids = words[:, :, 7].ravel()
    centers = []
    weights = []
    for k in range(K + 1):
        mask = ids == k if k < K else np.ones(len(ids), bool)
        c, w = regress(sizes[mask], fields[mask])
        centers.append(c)
        weights.append(w)
    DEST.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        DEST,
        weights=np.stack(weights),
        centers=np.stack(centers),
        support=np.bincount(ids).astype("u2"),
    )
    print(
        DEST,
        DEST.stat().st_size,
        hashlib.sha256(DEST.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    main()
