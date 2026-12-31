"""Predict correspondences on all 256 sites before seeing any test landmark."""

import json
from functools import lru_cache

import cv2
import numpy as np

from .data import ROOT
from .features import GRID, STEP, N, blocks

METHODS = ["coordinates", "dis", "direct", "uniform", "scrambled", "learned"]
SHIFT = (GRID[None] - GRID[:, None]) / STEP
DIST2 = np.sum(SHIFT**2, axis=2)
SITES = GRID / STEP
SCRAMBLE = np.random.default_rng(68147).permutation(len(GRID))


@lru_cache(maxsize=1)
def weights():
    data = json.loads((ROOT / "weights.json").read_bytes())
    a = np.array(data["weights"], dtype="f")
    return a / a.sum()


def encode(photo, controls=False):
    data = blocks(photo)

    def vectors(w):
        # Remove features common across a whole picture, with a floor on norm.
        desc = np.concatenate(
            [v * np.sqrt(a) for v, a in zip(data, w, strict=True)], axis=1
        )
        desc -= 0.7 * desc.mean(0, keepdims=True)
        return desc / np.sqrt((desc * desc).sum(1, keepdims=True) + 0.08)

    code = vectors(weights())
    if not controls:
        return code
    return code, vectors(np.full_like(weights(), 1 / len(data)))


def field(v):
    return np.ascontiguousarray(v.reshape(N, N, -1))


def prior(scores):
    return scores * 11.5 - DIST2 * (0.5 / 3.4**2)


def vote(scores):
    # Each potential link competes with alternatives in both images.
    initial = prior(scores)
    exp = np.exp(initial - initial.max())
    strength = exp / np.sqrt(
        exp.sum(1, keepdims=True) * exp.sum(0, keepdims=True) + 1e-25
    )
    affinity = strength**2

    def relax(w, spread):
        mass = w.sum(1)
        displacement = (w @ SITES) - mass[:, None] * SITES
        # Smooth numerator and denominator separately so repetitive areas
        # inherit a shift from surrounding high-confidence matches.
        data = field(np.column_stack([displacement, mass]))
        a = cv2.GaussianBlur(
            data, (0, 0), spread, borderType=cv2.BORDER_REPLICATE
        ).reshape(-1, 3)
        return a[:, :2] / (a[:, 2:] + 0.0025)

    v = relax(affinity, 2.5)
    for radius, blur in [(2.7, 1.5), (1.65, 0.85)]:
        distance = (
            DIST2
            - 2 * (SHIFT[:, :, 0] * v[:, 0:1] + SHIFT[:, :, 1] * v[:, 1:2])
            + (v * v).sum(1, keepdims=True)
        )
        w = affinity * np.exp((-0.5 / radius**2) * distance)
        v = 0.26 * v + 0.74 * relax(w, blur)
    return field(v * STEP)


def dis(source, target):
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)
    return cv2.remap(
        flow.calc(source, target, None), field(GRID), None, cv2.INTER_LINEAR
    )


def compare(a, b):
    gray, x, flat = a
    other, y, uniform = b
    s = x @ y.T
    direct = field(GRID[prior(s).argmax(1)] - GRID)
    return np.stack(
        [
            np.zeros_like(direct),
            dis(gray, other),
            direct,
            vote(flat @ uniform.T),
            vote(s[:, SCRAMBLE]),
            vote(s),
        ]
    )
