"""Bind the fitted motion to appearance and expose the editable control chain."""

import numpy as np

from joints.draw import transform

from .fit import ROOT, cloud, fingerprint


def compile_model(name):
    with np.load(ROOT / f"{name}_sensor.npz") as data:
        xyz, idx = cloud(data["depth"][0], data["poses"], float(data["focal"]))
    with np.load(ROOT / f"{name}_paint.npz") as paint:
        colors = np.rint(paint["rgb"][tuple(idx)] * (31 / 255)) * (255 / 31)
    with np.load(f"run/tree_{name}_fit.npz") as fit:
        model = dict(fit)
    if fingerprint(xyz) != model["digest"]:
        raise ValueError("sensor point order differs from fit")
    model.update(points=np.column_stack([xyz, colors]).astype("float32"), indices=idx)
    np.savez_compressed(ROOT / f"{name}.npz", **model)
    return model


def levels(parent):
    depth = np.zeros(len(parent), int)
    for i, j in enumerate(parent):
        while j >= 0:
            depth[i] += 1
            if depth[i] >= len(parent):
                raise ValueError("parent cycle")
            j = parent[j]
    return depth


def edit(model, action, method="tree"):
    codes, masks, parent = model["codes"], model["masks"], model["parent"]
    if len(action) != len(codes):
        raise ValueError("expected one fraction per probe")
    x = model["points"][:, :3].astype(float)
    y = x.copy()
    order = np.argsort(-levels(parent), kind="stable")
    if method == "reverse":
        order = order[::-1]
    elif method == "size":
        order = np.argsort(model["raw"].sum(1))
        masks = model["raw"]
    elif method == "still":
        return y
    elif method not in ("tree", "add", "exclusive"):
        raise ValueError(method)
    visited = np.zeros(len(x), bool)
    for i in order:
        m = masks[i]
        if method == "add":
            y += transform(x, m, codes[i], action[i]) - x
        else:
            y = transform(y, m & ~visited, codes[i], action[i])
            if method == "exclusive":
                visited |= m
    return y
