"""Source-disjoint narrated words and RGB5 observations from the previous pilot."""

from collections import Counter
from pathlib import Path

import numpy as np

from concepts.index import photos
from knowledge.fetch import digest

STORE = Path("cache/concepts")


def load(split):
    splits = ("fit", "revision") if split == "train" else (split,)
    if split == "external":
        with np.load(STORE / "open.npz") as f:
            grids = dict(zip(f["ids"], f["grids"], strict=True))
    else:
        grids = photos(split != "train", {"book": digest(Path("run/book.npy"))})
    parts = [np.load(STORE / (k + ".npz")) for k in splits]
    units, words, xy = [
        np.concatenate([a[field] for a in parts]) for field in ("source", "word", "xy")
    ]
    keys, idx = np.unique(units, return_inverse=True)
    field = np.stack([grids[u.split("/")[1]][:, :, :3] for u in keys])
    for a in parts:
        a.close()
    return field, idx, words, xy[:, 1:3].astype(int), units


def vocabulary(words):
    return sorted(w for w, n in Counter(words.tolist()).items() if n >= 12)
