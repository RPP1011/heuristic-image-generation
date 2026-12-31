"""Symmetric scene inference on coefficient sites and coarse environmental variables."""

from functools import lru_cache

import cv2
import numpy as np

from assemblies.relations import dictionary
from codec import GAIN

from .code import book

N = 128
M = 16
EDGE = 0.14
TIE = 0.32
OBS = 18.0
ENV = 52.0
STEPS = 32
CROSS = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


@lru_cache(1)
def tensors():
    # Bilinear edges between resolutions, with unit incident mass per fine site.
    x = (np.arange(N) + 0.5) * M / N - 0.5
    u = np.maximum(0, 1 - abs(x[:, None] - np.arange(M)))
    u /= u.sum(1, keepdims=True)
    # Each signed pattern contributes four low-order spatial coefficients.
    basis = dictionary().reshape(-1, 2, 2, 2, 2).mean((2, 4)).astype(float)
    # Restrict every decoder atom to the same four spatial moments.
    atoms = book().reshape(-1, 2, 2, 2, 2).mean((2, 4)).reshape(-1, 4).astype(float)
    return u, basis, atoms


def measures(node):
    """Emit sparse observations (site, RGB moments), never a subject raster."""
    ps = node["points"]
    data = np.array(ps, dtype=int)
    if data.ndim != 2 or data.shape[1] != 10 or not len(data):
        raise ValueError("Expected x, y, region, type, RGB and gains")
    x, y, _, k = data[:, :4].T
    if (
        k.min() < 0
        or k.max() > 63
        or abs(data[:, 4:]).max() > 31
        or data[:, 4:7].min() < 0
    ):
        raise ValueError("Invalid point type, color or gain")
    t = np.deg2rad(node["angle"])
    rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    scale = np.array([node["width"], node["height"]]) / 100.0
    if not np.all((scale >= 0.15) & (scale <= 20.48)):
        raise ValueError("Invalid width or height")
    xy = np.stack([x, y], 1)
    # Use a regular quadrature within each observed patch. Several landmarks
    # may constrain one unknown. No priority depends on the order of landmarks.
    count = np.maximum(2, np.ceil(2 * scale).astype(int))
    dx, dy = [(np.arange(n) + 0.5) * 4 / n - 2 for n in count]
    delta = np.stack(np.meshgrid(dx, dy), -1).reshape(-1, 2)
    location = ((xy[:, None] + delta) * scale) @ rot + [node["x"], node["y"]]
    indices = np.floor(location / 2).astype(int)
    keep = np.all((indices >= 0) & (indices < N), axis=-1)
    site = indices[..., 1] * N + indices[..., 0]
    _, basis, _ = tensors()
    gain = basis[
        k[:, None], (delta[:, 1] >= 0).astype(int), (delta[:, 0] >= 0).astype(int)
    ]
    evidence = data[:, None, 4:7] + gain[..., None] * data[:, None, 7:10]
    # Integer sufficient statistics make even exact conflicts order invariant.
    return site[keep], np.rint(evidence[keep] * 256).astype("i8")


def statistics(nodes):
    ids, values = zip(*(measures(g) for g in nodes), strict=True)
    ix = np.concatenate(ids)
    sums = np.stack(
        [np.bincount(ix, weights=v, minlength=N * N) for v in np.concatenate(values).T],
        1,
    )
    count = np.bincount(ix, minlength=N * N).reshape(N, N, 1)
    return count, sums.reshape(N, N, 3) / 256


def solve(problem, *, feedback=True, steps=STEPS):
    # Normal equations for the sum of squared differences over the graph.
    # All sites, occupied or otherwise, share the same fine and coarse edges.
    count, sums = statistics(problem["nodes"])
    u, _, _ = tensors()
    h0 = np.asarray(problem["ambient"], float).reshape(M, M, 3) / 256
    h = h0.copy()
    x = np.full((N, N, 3), 15.5)
    mass = np.outer(u.sum(0), u.sum(0))[..., None]
    inv = 1 / (OBS * count + 4 * EDGE + TIE)
    base = OBS * sums

    def project(a, b):
        return (a @ b.transpose(2, 0, 1) @ a.T).transpose(1, 2, 0)

    for _ in range(steps):
        nbr = cv2.filter2D(x, -1, CROSS, borderType=cv2.BORDER_REPLICATE)
        x = (base + EDGE * nbr + TIE * project(u, h)) * inv
        if feedback:
            h = (ENV * h0 + TIE * project(u.T, x)) / (ENV + TIE * mass)
    return x, h


def quantize(x):
    # Project the inferred moments directly onto the existing 256-atom book.
    # The planner never forms a 256 x 256 image.
    _, _, atoms = tensors()
    moments = x.reshape(64, 2, 64, 2, 3).transpose(0, 2, 1, 3, 4).reshape(4096, 4, 3)
    dc = moments.mean(1)
    delta = (moments - dc[:, None]).mean(2)
    scores = (delta @ atoms.T) * (255 / 31 / 4)
    code = scores.argmax(1)
    gain = np.digitize(scores.max(1), (GAIN[:-1] + GAIN[1:]) / 2)
    return (
        np.column_stack([np.rint(dc).clip(0, 31), code, gain])
        .astype("u1")
        .reshape(64, 64, 5)
    )


def infer(problem, **kwargs):
    return {"tokens": quantize(solve(problem, **kwargs)[0]).tolist()}
