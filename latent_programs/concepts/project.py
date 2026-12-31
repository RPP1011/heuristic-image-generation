"""Reverse correlation from anonymous grids. No words, pointer coordinates or masks."""

import hashlib
import json

import cv2
import numpy as np

from knowledge.fetch import digest

from .data import CACHE
from .features import DIM, SLICES, describe
from .index import photos
from .model import OUT


def quantize(x):
    scale = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-12) / 32767
    return np.rint(x / scale).astype(np.int16), scale.astype(np.float32)


def build():
    cv2.setNumThreads(1)
    manifest = json.loads((CACHE / "train.json").read_text())
    grids = photos(False, {"book": manifest["files"]["book"]})
    path = CACHE / "calibrate.npz"
    if digest(path) != manifest["folds"]["calibrate"]["sha256"]:
        raise ValueError("calibration inputs changed")
    with np.load(path) as data:
        ids = sorted({k.split("/")[1] for k in data["source"]})
    centers = np.arange(0, 32, 8)
    y, x = np.meshgrid(centers, centers, indexing="ij")
    rng = np.random.default_rng(215)
    # Jitter within each stratum. Fixed offsets create visible seams where
    # every photo would lose one row or column of probes simultaneously.
    y = y.ravel() + rng.integers(8, size=(len(ids), 16))
    x = x.ravel() + rng.integers(8, size=(len(ids), 16))
    # Each address contributes only where the offset falls inside the image.
    # Compute by address rather than materializing 37,760 translated grids.
    all_grids = np.stack([grids[k] for k in ids])
    desc = (
        np.stack([describe(g)[yy, xx] for g, yy, xx in zip(all_grids, y, x)]).astype(
            np.float32
        )
        / 127
    )
    desc[:, :, SLICES["place"]] = 0
    rgb = all_grids[:, :, :, [0, 1, 2, 4]].astype(np.float32)
    source = desc.reshape(-1, DIM)
    source = source - source.mean(0)
    cov = source.T @ source / len(source)
    sum_x = np.zeros((32, 32, DIM), np.float64)
    sum_y = np.zeros((32, 32, 4), np.float64)
    xy = np.zeros((32, 32, 4, DIM), np.float64)
    count = np.zeros((32, 32), np.int64)
    addresses = y * 32 + x
    for address in np.unique(addresses):
        i, k = divmod(int(address), 32)
        rows, columns = np.where(addresses == address)
        v = desc[rows, columns]
        # Accumulate the image in coordinates relative to (i,k).
        slices = tuple(slice(max(16 - z, 0), min(48 - z, 32)) for z in (i, k))
        pixels = tuple(slice(max(z - 16, 0), min(16 + z, 32)) for z in (i, k))
        data = rgb[(rows, *pixels)]
        sum_x[slices] += v.sum(0, dtype=np.float64)
        sum_y[slices] += data.sum(0, dtype=np.float64)
        xy[slices] += (data.reshape(len(v), -1).T @ v).reshape(*data.shape[1:], DIM)
        count[slices] += len(v)
    mean = sum_y / count[..., None]
    cross = (
        xy / count[..., None, None]
        - mean[..., None] * (sum_x / count[..., None])[..., None, :]
    )
    values, scale = quantize(cross.reshape(-1, DIM).T)
    np.savez_compressed(
        OUT / "projection.npz",
        mean=mean.astype(np.float32),
        cov=cov,
        cross=values,
        scale=scale,
    )
    info = {
        "inputs": len(ids),
        "probes": len(source),
        "min_count": int(count.min()),
        "max_count": int(count.max()),
        "source_digest": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "coefficients": digest(OUT / "projection.npz"),
    }
    (OUT / "projection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    build()
