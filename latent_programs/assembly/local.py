"""A shared vocabulary of quantized densities in the local frames of five parts."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .part_words import box, frame, pack, unpack
from .split_parts import divide

FILE = Path("run/assembly_local.npz")
SIDE = 12
MASS = np.array([0.035, 0.095, 0.225, 0.50])
K = 64


def order(word):
    # The longest interval is canonical X, then Y, then Z. No extra orientation bits.
    return np.argsort(-word[3:6].astype(int), kind="stable")


def extract(xyz):
    labels, trace = divide(xyz)
    words, features = extract_groups(xyz, labels, 5)
    return words, features, trace


def extract_groups(xyz, labels, count):
    """Describe a dense partition with each label 0..count-1 present."""
    words = np.zeros((count, 8), np.int64)
    density = np.zeros((count, SIDE, SIDE, SIDE), np.float32)
    for j, w in enumerate(words):
        p = xyz[labels == j]
        w[:6] = box(p)
        w[6] = int(np.argmin(np.abs(np.log(MASS / (len(p) / len(xyz))))))
        mid = (p.max(0) + p.min(0)) / 2
        half = np.ptp(p, axis=0) / 2 + 1 / 32
        canonical = ((p - mid) / half)[:, order(w)]
        ids = np.floor((canonical + 1) * (SIDE / 2)).clip(0, SIDE - 1).astype(int)
        np.add.at(density[j], tuple(ids.T), 1 / len(p))
    v = gaussian_filter(density, (0, 0.73, 0.73, 0.73), mode="reflect")
    return words, np.sqrt(v).reshape(count, -1)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def allocate(words):
    mass = MASS[words[:, 6]]
    real = 2048 * mass / mass.sum()
    counts = np.floor(real).astype(int)
    ids = np.argsort(counts - real, kind="stable")[: 2048 - counts.sum()]
    counts[ids] += 1
    return counts


def draw(density, count, power):
    # Equal shape, count and power give exactly the same local sample sequence.
    rng = np.random.default_rng(674)
    cdf = np.cumsum(density.astype(float) ** power)
    if cdf[-1] <= 0:
        raise ValueError("empty density")
    ids = np.searchsorted(
        cdf, (np.arange(count) + rng.random(count)) * (cdf[-1] / count)
    )
    cells = np.column_stack(np.unravel_index(ids, (SIDE,) * 3))
    return (cells + rng.random(cells.shape)) * (2 / SIDE) - 1


class Local:
    def __init__(self, weights):
        self.bank = unit(weights["bank"].astype("f"))
        self.mean = unit(weights["mean"].astype("f"))
        self.index = weights["programs"]

    def encode(self, xyz):
        words, v, trace = extract(xyz)
        scores = v @ self.bank.T
        words[:, 7] = scores.argmax(1)
        runner = np.argsort(-scores, axis=1, kind="stable")[:, :2]
        best = np.take_along_axis(scores, runner, axis=1)
        return words, {
            "cuts": trace,
            "runner": runner.tolist(),
            "cosine": best.tolist(),
        }

    def decode(self, words, power=4, mean=False):
        words = unpack(pack(words))
        if not np.isfinite(power) or power <= 0:
            raise ValueError("expected positive power")
        counts = allocate(words)
        groups = []
        for w, n in zip(words, counts, strict=True):
            mid, half = frame(w[:6])
            density = self.mean if mean else self.bank[w[7]]
            samples = draw(density, n, power)
            delta = np.empty_like(samples)
            delta[:, order(w)] = samples
            groups.append((mid + delta * half).clip(-1, 1))
        return np.vstack(groups), np.repeat(np.arange(5), counts)
