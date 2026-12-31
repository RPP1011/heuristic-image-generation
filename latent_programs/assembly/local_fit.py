"""Learn 64 movable density prototypes without labels, pose tags or object names."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from .fetch import ROOT, get
from .local import FILE, K, extract, unit
from .rotate_data import shell


def process(xyz):
    words, v, _ = extract(shell(xyz))
    return words, v


def quantize(x):
    return np.rint(x * 255 / x.max(-1, keepdims=True)).clip(0, 255).astype(np.uint8)


def fit(features):
    rng = np.random.default_rng(968)
    best = np.full(len(features), 2.0)
    seeds = []
    for _ in range(K):
        i = rng.choice(len(features), p=best / best.sum())
        seeds.append(features[i])
        best = np.maximum(0, np.minimum(best, 1 - features @ features[i]))
    centers = np.stack(seeds)
    last = None
    log = []
    for _ in range(20):
        cosine = features @ centers.T
        ids = cosine.argmax(1)
        log.append(float(cosine.max(1).mean()))
        if np.array_equal(last, ids):
            break
        for j in range(K):
            if (ids == j).any():
                centers[j] = features[ids == j].mean(0)
        centers = unit(centers)
        last = ids
    return quantize(centers), quantize(features.mean(0)), np.asarray(log)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    if (
        get("train0.h5")
        != json.loads(Path("assembly/hashes.json").read_text())["train0.h5"]
    ):
        raise ValueError("training shard changed")
    with h5py.File(ROOT / "train0.h5") as f:
        source = f["data"][:]
    print("loaded", source.shape, flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        words, features = zip(*pool.map(process, source, chunksize=8), strict=True)
    words = np.stack(words)
    x = np.vstack(features)
    print("parts", x.shape, flush=True)
    bank, mean, progress = fit(x)
    words[:, :, 7] = (x @ unit(bank.astype("f")).T).argmax(1).reshape(-1, 5)
    FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        FILE, bank=bank, mean=mean, programs=words.astype(np.uint8), progress=progress
    )
    print("fit", progress.round(4), flush=True)
    print(
        FILE,
        FILE.stat().st_size,
        hashlib.sha256(FILE.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    main()
