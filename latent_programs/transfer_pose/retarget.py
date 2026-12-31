"""Map anonymous control slots between two calibrated programs."""

import numpy as np

from tree.program import levels


def roles(parent):
    depth = levels(parent)
    descendants = np.zeros(len(parent), int)
    for i in np.argsort(-depth):
        if parent[i] >= 0:
            descendants[parent[i]] += 1 + descendants[i]
    return list(zip(depth.tolist(), descendants.tolist(), strict=True))


def mapping(src, dst, mode="tree"):
    a, b = roles(src["parent"]), roles(dst["parent"])
    idx = np.full(len(b), -1, int)
    if mode == "tree":
        for j, role in enumerate(b):
            if a.count(role) == 1 and b.count(role) == 1:
                idx[j] = a.index(role)
    elif mode in ("slot", "size"):

        def order(m):
            if mode == "slot":
                return np.arange(len(m["parent"]))
            return np.argsort(-m["raw"].sum(1), kind="stable")

        for i, j in zip(order(src), order(dst), strict=False):
            idx[j] = i
    else:
        raise ValueError("unknown mapping")
    return idx


def apply(q, idx):
    values = np.asarray(q)
    return np.where(idx >= 0, values[..., np.maximum(idx, 0)], 0)
