"""Interpolate sparse displacement observations without an attraction to zero."""

import json

import cv2
import numpy as np

from constellations.fill import photos
from transport.features import GRID, SIDE, STEP, N
from transport.match import DIST2

from .data import ROOT
from .predict import METHODS, PREVIOUS, SCALE, clip_tasks, masked, pack
from .score import fields

ALL = METHODS + ["spread", "permuted", "shrunk", "free"]
WEIGHT = np.exp(-DIST2 / (2 * 2.55**2))


def transfer(delta, hole, mirror):
    missing = hole.ravel()
    visible = ~missing
    out = np.repeat(delta[None], 4, axis=0).reshape(4, -1, 2)
    if not missing.any() or not visible.any():
        return out.reshape(4, N, N, 2)
    v = delta.copy().reshape(-1, 2)
    reflection = SIDE - 1 - 2 * GRID[:, 0]
    if mirror:
        v[:, 0] = reflection - v[:, 0]
    kernel = WEIGHT[missing][:, visible]

    def solve(obs, scales, prior):
        w = kernel
        for radius in [*scales, None]:
            estimate = (w @ obs) / np.maximum(1e-10, w.sum(1, keepdims=True) + prior)
            if radius is not None:
                err = estimate[:, None] - obs[None]
                w = kernel / (1 + (err[..., 0] ** 2 + err[..., 1] ** 2) / radius**2)
        if mirror:
            estimate[:, 0] = reflection[missing] - estimate[:, 0]
        return estimate

    xy = v[visible]
    scales = [24, 14, 9]
    out[0, missing] = solve(xy, [], 0)
    out[1, missing] = solve(np.roll(xy, len(xy) // 2, axis=0), scales, 0)
    out[2, missing] = solve(xy, scales, 1)
    out[3, missing] = solve(xy, scales, 0)
    return out.reshape(4, N, N, 2)


def low(image):
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    v = y.reshape(N, STEP, N, STEP).std((1, 3))
    return v / (v + 6) <= 0.055


def run():
    cv2.setNumThreads(1)
    for key in ["clips", "spair"]:
        with np.load(ROOT / (key + ".npz")) as f:
            flip = f["mirror"]
            d = f["delta"].astype("f") / SCALE if key == "clips" else fields()
        if key == "spair":
            pairs = json.loads((PREVIOUS / "held.json").read_bytes())["pairs"]
            sources = (photos()[a] for a, _ in pairs)
        else:
            sources = (np.load(a) for _, _, a, _ in clip_tasks())
        out = []
        weak = []
        for i, (src, moves, mirror) in enumerate(zip(sources, d, flip, strict=True)):
            mask = low(masked(src, i % 4))
            weak.append(mask)
            out.append(pack(transfer(moves[-1], mask, mirror)))
        np.savez_compressed(
            ROOT / (key + "-gaps.npz"),
            delta=out,
            weak=weak,
            methods=ALL[-4:],
            scale=SCALE,
        )
        print(key, len(out), flush=True)


if __name__ == "__main__":
    run()
