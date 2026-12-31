"""A truncated motion cost on chains of adjacent RGB patches."""

import cv2
import numpy as np

from constellations.match import OFFSET
from transport.features import GRID, SIDE, STEP, N
from transport.match import DIST2, field

R = 9
K = 2 * R + 1
DELTAS = np.indices((K, K))[::-1].transpose(1, 2, 0).reshape(-1, 2).astype("f") - R
INDEX = np.arange(N * N).reshape(N, N)
TARGET = GRID[:, None] / STEP + DELTAS[None]
VALID = ((TARGET >= 0) & (TARGET < N)).all(2)
IDS = np.clip(TARGET.astype(int), 0, N - 1)
TO = IDS[..., 1] * N + IDS[..., 0]
SMALL = np.ones((3, 3), "uint8")
LARGE = np.ones((5, 5), "uint8")


def local(src, dst):
    _, a, w = src
    _, b, v = dst
    sim = a @ b.T
    # Match strength relative to the two sites' alternative correspondences.
    likelihood = sim * 14 - DIST2 * 0.022
    mass = np.exp(likelihood - likelihood.max())
    mutual = mass / np.sqrt(
        mass.sum(1, keepdims=True) * mass.sum(0, keepdims=True) + 1e-22
    )
    support = np.minimum(1, w * 1.75) * (0.5 + 0.5 * v.T)
    data = support * (sim * 9 + 0.48 * np.log(np.maximum(1e-8, mutual)))
    scores = data[np.arange(N * N)[:, None], TO] - 0.022 * (DELTAS**2).sum(1)
    return np.where(VALID, scores, -1e4).astype("f")


def step(value):
    # Max-plus convolution with three distance bands and a discontinuity cap.
    v = value.reshape(K, K, N)
    high = v.max((0, 1), keepdims=True)
    near = cv2.dilate(v, SMALL) - 1.15
    far = cv2.dilate(v, LARGE) - 2.10
    out = np.maximum(v, np.maximum(near, far)) - high
    return np.maximum(out, -4.15).reshape(K * K, N)


def paths(unary):
    grid = unary.T.reshape(K * K, N, N)
    support = np.zeros_like(grid)
    for scan, acc in [(grid, support), (grid.swapaxes(1, 2), support.swapaxes(1, 2))]:
        for sign in (1, -1):
            prev = np.zeros((K * K, N), "f")
            for j in range(N - 1):
                i = j if sign > 0 else N - 1 - j
                prev = step(scan[:, i] + prev)
                acc[:, i + sign] += prev
    return support.reshape(K * K, N * N).T.copy()


def choose(score, mirror):
    j = score.argmax(1)
    d = ((DELTAS[None] - DELTAS[j, None]) ** 2).sum(-1)
    mass = np.exp(1.22 * (score - score.max(1, keepdims=True)) - 0.52 * d)
    shift = (mass @ DELTAS) / mass.sum(1, keepdims=True) * STEP
    if mirror:
        shift[:, 0] = SIDE - 1 - 2 * GRID[:, 0] - shift[:, 0]
    return field(shift)


def solve(src, dst, mirror=False, controls=False):
    score = local(src, dst)
    full = choose(score + 0.60 * paths(score), mirror)
    if not controls:
        return full
    broken = paths(score[OFFSET])[OFFSET]
    return [choose(score, mirror), choose(score + 0.60 * broken, mirror), full]
