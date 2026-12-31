"""A 160-bit program decoded without access to input images or training exemplars."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .observe import K, N, P

WEIGHTS = Path("run/assembly.npz")


def pack(q):
    q = np.asarray(q)
    if q.shape != (P,) or q.dtype.kind not in "iu" or q.min() < 0 or q.max() >= K:
        raise ValueError("expected 32 five-bit integers")
    return np.packbits(
        ((q[:, None] >> np.arange(4, -1, -1)) & 1).astype(np.uint8)
    ).tobytes()


def unpack(raw):
    if len(raw) != 20:
        raise ValueError("expected a 20-byte program")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(P, 5)
    return bits @ np.array([16, 8, 4, 2, 1])


def hull(pair):
    """Distribute estimated mass along rays consistent with both observed projections."""
    a, b = gaussian_filter(pair.astype("f"), (0, 0.72, 0.72), mode="constant")
    mass = np.maximum(a.sum(0), b.sum(0)) * 1.5
    v = a[:, :, None] * b.T[None, :, :]
    v *= mass[None, :, None] / np.maximum(v.sum((0, 2))[None, :, None], 1e-7)
    return np.sqrt(v.clip(0, 1)).ravel()


def rays(field):
    f = field.reshape(-1, N, N, N) ** 2
    return np.stack([f.sum(3), f.sum(1).transpose(0, 2, 1)], axis=1).reshape(len(f), -1)


def points(field):
    """Deterministic stratification of a density. The same 2,048 draws for all methods."""
    mass = np.maximum(field.astype(float), 0).ravel() ** 4
    if not np.isfinite(mass).all() or not mass.any():
        raise ValueError("empty density")
    rng = np.random.default_rng(106)
    cdf = np.cumsum(mass)
    ids = np.searchsorted(cdf, cdf[-1] * (np.arange(2048) + rng.random(2048)) / 2048)
    p = np.column_stack(np.unravel_index(ids, (N, N, N)))
    return (p + rng.random(p.shape)) * (2 / N) - 1, ids


class Vocabulary:
    def __init__(self, weights, mode):
        self.mode = mode
        self.index = weights[mode + "_index"]
        self.groups = weights[mode + "_map"]
        self.cells = np.argsort(self.groups, kind="stable").reshape(P, -1)
        self.bank = weights[mode + "_bank"].astype("f") / 255.0
        self.mass = np.sum(self.bank**2, axis=2)
        self.tables = []
        for ids, options in zip(self.cells, self.bank, strict=True):
            f = np.zeros((K, N**3), "f")
            f[:, ids] = options
            table = rays(f)
            live = np.flatnonzero(table.any(0))
            self.tables.append((live, table[:, live].copy()))

    def decode(self, q):
        out = np.zeros(N**3, "f")
        out[self.cells] = self.bank[np.arange(P), unpack(pack(q))]
        return out

    def encode(self, pair):
        x = hull(pair)
        costs = (
            self.mass
            - 2 * np.einsum("pki,pi->pk", self.bank, x[self.cells])
            + np.sum(x[self.cells] ** 2, axis=1)[:, None]
        )
        q = costs.argmin(1)
        initial = q.copy()
        current = rays(self.decode(q))[0]
        target = gaussian_filter(
            pair.astype("f"), (0, 0.72, 0.72), mode="constant"
        ).ravel()
        trace = []
        # Revisit every choice in context of the other 31 regions.
        for sweep in range(3):
            for i in range(P) if sweep != 1 else reversed(range(P)):
                live, table = self.tables[i]
                base = current[live] - table[q[i]]
                estimate = 1 - np.exp(-0.4 * np.maximum(0, base + table))
                value = np.sum((target[live] - estimate) ** 2, axis=1) + 0.15 * costs[i]
                win = int(value.argmin())
                if win != q[i]:
                    trace.append(
                        [
                            sweep,
                            i,
                            int(q[i]),
                            win,
                            round(float(value[q[i]] - value[win]), 6),
                        ]
                    )
                    current[live] = base + table[win]
                    q[i] = win
        distances = (self.index != q).sum(1)
        return q, {
            "start": initial.tolist(),
            "changes": trace,
            "closest_id": int(distances.argmin()),
            "different_slots": int(distances.min()),
        }


class Linear:
    def __init__(self, weights):
        self.low = weights["low"]
        self.step = weights["step"]
        self.mean = weights["mean"].astype("f") / 255.0
        self.basis = weights["basis"].astype("f") * weights["scale"][:, None]
        self.index = weights["linear_index"]

    def encode(self, pair):
        f = hull(pair)
        proj = self.basis @ (f - self.mean)
        return np.rint((proj - self.low) / self.step).clip(0, K - 1).astype(int)

    def decode(self, q):
        return np.maximum(
            0, self.mean + (self.low + self.step * unpack(pack(q))) @ self.basis
        )
