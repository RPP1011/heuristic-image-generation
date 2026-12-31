"""Replay 12-byte rigid steps and transfer learned assignments to untracked samples."""

import numpy as np
from scipy.spatial import cKDTree

from joints.draw import transform

from .learn import load_tracks
from .track import input_cloud

METHODS = ("still", "flow", "local", "space", "recent", "offset", "part")


def apply(x, labels, codes, h):
    out = x.copy()
    for i in np.unique(labels):
        active = labels == i
        out[active] = transform(x[active], np.ones(active.sum(), bool), codes[i], h)
    return out


def prepare(name):
    with np.load(f"run/passive_{name}.npz") as data:
        m = dict(data)
    anchor = m["mm"] / 1000.0
    x, idx = input_cloud(name)
    n = len(anchor)
    if not np.array_equal(x[:n], anchor):
        raise ValueError("anchor mismatch")
    m["xyz"] = x
    m["idx"] = idx
    m["neighbor"] = np.r_[np.arange(n), cKDTree(anchor).query(x[n:])[1]]
    return m


def predict(m, h, method="part"):
    x = m["xyz"]
    if method == "still":
        return x
    if method == "flow":
        return x + h * m["delta"][m["neighbor"]]
    return apply(x, m[method][m["neighbor"]], m[method + "_codes"], h)


def with_baseline(name):
    m = prepare(name)
    tracks = load_tracks(name)
    m["delta"] = tracks[0] - tracks[1]
    return m
