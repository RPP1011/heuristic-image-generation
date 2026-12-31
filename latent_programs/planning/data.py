"""Continuous observations and their best matching frozen contrast codes."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from codec import heldout
from continuum.grid import reduce

ROOT = Path("cache/planning")


def trees():
    with np.load("run/continuum.npz") as f:
        return {
            n: {k.split("_", 1)[1]: f[k] for k in f if k.startswith(str(n) + "_")}
            for n in [8, 16]
        }


def split_ids(fine, coarse, centers):
    b, n = coarse.shape[:2]
    z = fine.reshape(b, n, 2, n, 2, 3).transpose(0, 1, 3, 2, 4, 5)
    deltas = (z - coarse[:, :, :, None, None, :]).reshape(-1, 12)
    energy = (centers**2).sum(1) * 0.5
    return np.concatenate(
        [
            (batch @ centers.T - energy).argmax(1).astype("u1")
            for batch in np.array_split(deltas, 1 + len(deltas) // 32768)
        ]
    ).reshape(b, n, n)


def pyramid(colors):
    return {
        32: colors,
        16: (mid := reduce(colors)),
        8: (top := reduce(mid)),
        4: reduce(top),
    }


def train_masks(ids):
    test = heldout(ids)
    # Independent shuffle within the existing fit fold for mixing-weight calibration.
    rng = np.random.default_rng(4108)
    val = np.zeros(len(ids), bool)
    val[rng.permutation(np.flatnonzero(~test))[: min(1800, (~test).sum() // 9)]] = True
    return ~test & ~val, val, test


def prepare():
    from regions.fit import ARCHIVE
    from regions.lvis import read_data
    from regions.sources import ZIP

    src = np.load("cache/scenery/samples.npz")
    ids = src["ids"]
    colors = src["grids"][..., :3]
    layers = pyramid(colors.astype("f"))
    w = trees()
    result = {
        str(n): split_ids(layers[2 * n], layers[n], w[max(n, 8)]["centers"])
        for n in [4, 8, 16]
    }
    caps = defaultdict(list)
    for row in read_data(ZIP, ARCHIVE, "annotations/captions_train2017.json")[
        "annotations"
    ]:
        caps[row["image_id"]].append(row["caption"])
    assert all(caps[int(i)] for i in ids)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(
        ROOT / "evidence.npz",
        ids=ids,
        colors=colors,
        texts=[" ".join(caps[int(i)]) for i in ids],
        **result,
    )
    print("Prepared", len(ids), [int(q.sum()) for q in train_masks(ids)], flush=True)


def fit_one(name):
    from importlib import import_module

    agent = import_module("planning." + name)
    src = np.load(ROOT / "evidence.npz")
    train = train_masks(src["ids"])[0]
    codes = {n: src[str(n)][train] for n in [4, 8, 16]}
    tree = trees()
    centers = {n: tree[max(n, 8)]["centers"] for n in codes}
    args = [codes, centers]
    if name == "intent":
        args.append(src["texts"][train].tolist())
    weights = agent.fit(*args)
    dest = Path("run/plan_" + name + ".npz")
    np.savez_compressed(dest, **weights)
    print(name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        fit_one(sys.argv[1])
    else:
        prepare()
