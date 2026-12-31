"""Learn a term from signed evidence at two addresses, then compile its field."""

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from knowledge.observations import bucket

from .features import DIM, SLICES, WIDTHS, describe, unit

OUT = Path(os.environ.get("CONCEPT_RUN", "run/concepts"))
BLOCKS = tuple(WIDTHS)
KERNELS = ("direct", "shared")
COLUMNS = tuple(f"{k}/{b}" for k in KERNELS for b in BLOCKS)


@lru_cache(maxsize=20000)
def fold(w):
    return bucket("type/" + w) // 20


def role(rotation, word):
    d = (fold(word) - rotation) % 5
    return "held" if d == 0 else "calibrate" if d <= 2 else "basis"


def address_pair(grid, point, other):
    """Addresses are (x,y) grid coordinates."""
    if any(
        len(p) != 2 or any(type(v) is not int or not 0 <= v < 32 for v in p)
        for p in (point, other)
    ):
        raise ValueError("each address must be a pair of grid coordinates in 0..31")
    x, y = point
    xx, yy = other
    if (x - xx) ** 2 + (y - yy) ** 2 < 64:
        raise ValueError("use a second address at least eight cells away")
    phi = describe(grid)
    return phi[y, x].astype(np.int16) - phi[yy, xx]


@dataclass
class Evidence:
    names: np.ndarray
    n: np.ndarray
    sums: np.ndarray

    def plus(self, other):
        if not np.array_equal(self.names, other.names):
            raise ValueError("different vocabularies")
        return Evidence(self.names, self.n + other.n, self.sums + other.sums)


def dictionary(memory, rotation):
    """Only sufficiently supported background words may shape the metric."""
    rows = np.array([role(rotation, w) == "basis" for w in memory.names]) & (
        memory.n >= 24
    )
    if not rows.any():
        raise ValueError("no stable dictionary terms")
    count = memory.n[rows, None].astype(np.float32)
    scale = np.sqrt(count / (count + 32))
    maps = {}
    for name, s in SLICES.items():
        direction = unit(memory.sums[rows, s].astype(np.float32)) * scale
        maps[name] = direction.T @ direction
    return maps


def keys(sums, counts, maps):
    """Compiled directions for raw and dictionary-mediated comparisons.

    D.T D v = sum_i D_i <D_i,v>. No held term selects the basis D.
    Finite support limits the influence of small noisy contrasts.
    """
    strength = np.sqrt(np.asarray(counts, np.float32).reshape(-1, 1))
    raw = sums.astype(np.float32) / 127
    out = np.zeros((len(counts), 2, DIM), np.float32)
    for name, s in SLICES.items():
        v = raw[:, s]
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        confidence = norm / (norm + strength + 1e-6) * strength / (strength + 3)
        out[:, 0, s] = unit(v) * confidence
        out[:, 1, s] = unit(v @ maps[name]) * confidence
    return out


def contrasts(x, index, templates):
    """One signed comparison per kernel and feature group. No absolute scores."""
    result = np.empty((len(index), len(COLUMNS)), np.float32)
    for j, s in enumerate(SLICES.values()):
        for k in range(2):
            result[:, j + k * len(BLOCKS)] = (
                np.einsum("nd,nd->n", x[:, s], templates[index, k, s]) / 127
            )
    return result


def read_memory(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            Evidence(data["names"], data[key + "_n"], data[key + "_sums"])
            for key in ("initial", "later")
        )


def signed_field(template, weights):
    """Compile one linear filter. Integers are fitted in units of 1/4096."""
    w = np.asarray(weights, np.float32).reshape(2, -1) / 4096
    out = np.empty(DIM, np.float32)
    for j, s in enumerate(SLICES.values()):
        out[s] = w[:, j] @ template[:, s]
    return out


class Learner:
    """Frozen transferable rules with separate, revisable user evidence."""

    def __init__(self, root=OUT):
        self.initial, self.later = read_memory(root / "memory.npz")
        self.total = self.initial.plus(self.later)
        self.lookup = {name: i for i, name in enumerate(self.total.names)}
        self.program = json.loads((root / "rules.json").read_text())
        if tuple(self.program["columns"]) != COLUMNS:
            raise ValueError("incompatible feature layout")
        self.maps = [dictionary(self.initial, r) for r in range(5)]
        self.extra = {}

    def teach(self, word, grid, point, other):
        if not word or word in self.lookup:
            raise ValueError("choose a fresh identifier for a new concept")
        delta = address_pair(grid, point, other)
        source = hashlib.sha256(grid.tobytes()).hexdigest()
        items = self.extra.setdefault(word, {})
        if source in items:
            raise ValueError("a grid can only teach a term once")
        items[source] = delta.tolist()
        return len(items)

    def evidence(self, word, stage="revised"):
        if stage == "unseen":
            return 0, np.zeros(DIM, np.int32)
        if stage not in ("initial", "revised"):
            raise ValueError("invalid stage")
        if word in self.lookup:
            row = self.lookup[word]
            mem = self.initial if stage == "initial" else self.total
            return int(mem.n[row]), mem.sums[row]
        items = self.extra.get(word, {})
        return len(items), sum(
            (np.asarray(d, np.int32) for d in items.values()), np.zeros(DIM, np.int32)
        )

    def compile(self, word, stage="revised", variant="full"):
        n, counts = self.evidence(word, stage)
        # All arbitrary fresh identifiers use one fixed rule. Spelling cannot
        # change a newly taught prediction. Benchmark terms use their held fold.
        r = fold(word) if word in self.lookup else 0
        t = keys(counts[None], [n], self.maps[r])[0]
        weights = self.program["folds"][r][variant]
        return signed_field(t, weights)

    def locate(self, word, grid, stage="revised", variant="full"):
        phi = describe(grid).astype(np.float32) / 127
        return phi @ self.compile(word, stage, variant)

    def explain(self, word, grid, point, other, stage="revised"):
        delta = address_pair(grid, point, other).astype(np.float32) / 127
        filt = self.compile(word, stage)
        effect = {name: float(delta[s] @ filt[s]) for name, s in SLICES.items()}
        return {
            "term": word,
            "support": self.evidence(word, stage)[0],
            "contributions": effect,
            "probability_first": float(1 / (1 + np.exp(-2 * sum(effect.values())))),
        }
