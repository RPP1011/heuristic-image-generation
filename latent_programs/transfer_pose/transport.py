"""Assign a new observation to its frozen control program and reuse it in another pose."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from joints.draw import encode, transform
from tree.fit import cloud
from tree.probe import select

from .read import ROOT, Decoder, quantize


def forecast(q, h, accel=0.5):
    u = q[-1] - q[-2]
    a = u - (q[-2] - q[-3])
    return q[-1] + h * u + accel * h * (h + 1) / 2 * a


def observation(name):
    with np.load(ROOT / f"{name}_sensor.npz") as data:
        poses, d, f = data["poses"], data["depth"][-1], float(data["focal"])
    x, idx = cloud(d, poses, f)
    with np.load(ROOT / f"{name}_rgb.npz") as data:
        rgb = data["rgb"][-1][tuple(idx)]
    enc = encode(
        np.column_stack([x, rgb, idx[0]]),
        list(zip(poses, [f] * len(d), d, strict=True)),
    )
    return x, idx, enc, f


def tracks(name):
    with np.load(ROOT / f"{name}_tracks.npz") as data:
        return np.concatenate([data["mm"][None], data["delta"]]).cumsum(0) / 1000.0


class Bound:
    def __init__(self, model, x, q, mode="tree"):
        self.dec = Decoder(model, mode, limit=0)
        self.q = q
        self.x = x
        self.original = self.dec.forward(q[-1])
        self.dist, self.idx = cKDTree(self.original).query(x)
        self.masks = model["masks"][:, self.idx]
        self.labels = (1 << np.arange(len(self.masks))) @ self.masks
        self.ref_labels = (1 << np.arange(len(self.masks))) @ model["masks"]
        self.codes = model["codes"]
        self.rest = x
        if mode == "tree":
            for i in self.dec.order[::-1]:
                self.rest = transform(
                    self.rest, self.masks[i], self.codes[i], -q[-1, i]
                )

    def pose(self, target):
        if self.dec.mode == "add":
            return self.x + (self.dec.forward(target) - self.original)[self.idx]
        out = self.rest
        for i in self.dec.order:
            out = transform(out, self.masks[i], self.codes[i], target[i])
        return out

    def future(self, h, accel=0.5):
        return self.pose(quantize(forecast(self.q, h, accel)) / 255.0)


def assemble(name, include_color=False):
    x, idx, enc, f = observation(name)
    model, _ = select(name)
    estimates = json.loads(Path("run/pose_fresh.json").read_text())[name]
    methods = {}
    for method in ("tree", "add"):
        q = np.asarray(estimates[method]["codes"]) / 255.0
        methods[method] = Bound(model, x, q, method)
    if include_color:
        color = json.loads(Path("run/pose_color_fresh.json").read_text())["robots"][
            name
        ]
        methods["color"] = Bound(model, x, np.asarray(color["codes"]) / 255.0)
    return model, x, idx, enc, f, methods
