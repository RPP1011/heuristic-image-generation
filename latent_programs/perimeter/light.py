"""Relate sparse local measurements to one editable ambient light field."""

import numpy as np


def attach(p, refs):
    return {**p, "light_reference": refs}


def reference(meta, vocab):
    refs = []
    for e in meta["entities"]:
        a = vocab[e["noun"]][e["pose"]][2].astype(float)
        exterior = np.ones((16, 16), bool)
        exterior[2:-2, 2:-2] = False
        refs.append((a[exterior].mean(0) * 31 / 255 + e["shift"]).tolist())
    return refs


def illuminant(ambient):
    a = np.asarray(ambient, dtype=float) / 256.0
    if a.shape != (32, 32, 3) or a.min() < 0 or a.max() > 31:
        raise ValueError("Invalid ambient grid")
    k = np.arange(32)
    window = (np.abs(k[:, None] - k) <= 6).astype(float)
    mass = window.sum(1)
    local = (window @ a.transpose(2, 0, 1) @ window.T).transpose(1, 2, 0)
    return (a.mean((0, 1)) + local / np.outer(mass, mass)[..., None]) / 2


def expose(node, reference, field):
    a = np.array(node["points"], dtype=int)
    t = np.deg2rad(node["angle"])
    rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    scale = np.array([node["width"], node["height"]]) / 100
    xy = (a[:, :2] * scale) @ rot + [node["x"], node["y"]]
    x, y = np.floor(xy / 8).astype(int).clip(0, 31).T
    light = field[y, x] + 4.0
    ref = np.asarray(reference, dtype=float) + 4.0
    if ref.shape != (3,) or ref.min() <= 0:
        raise ValueError("Invalid reference")
    ratio = light.mean(1, keepdims=True) / ref.mean()
    factor = ratio**0.75 * (light / ref / ratio) ** 0.25
    for i, lo in ((4, 0), (7, -31)):
        a[:, i : i + 3] = np.rint(a[:, i : i + 3] * factor).clip(lo, 31)
    return {**node, "points": a.tolist()}


def condition(p):
    if "light_reference" not in p:
        return p
    field = illuminant(p["ambient"])
    nodes = [
        expose(node, ref, field)
        for node, ref in zip(p["nodes"], p["light_reference"], strict=True)
    ]
    return {k: v for k, v in p.items() if k != "light_reference"} | {"nodes": nodes}
