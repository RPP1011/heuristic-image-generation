"""Shared shape decoder with exact 32-grid bounds in a 20-byte object."""

import numpy as np

from .local import draw, order
from .observe import raster
from .part_words import HALF_EXTENTS
from .range_words import canonical, pack, unpack
from .split_parts import divide


def frame(record):
    lo, hi = record[:3].astype(int), record[3:6].astype(int)
    return (lo + hi + 1) / 32 - 1, (hi - lo + 1) / 32


def mass(records, mode):
    widths = records[:, 3:6].astype(float) - records[:, :3] + 1
    area = np.sum(widths * np.roll(widths, 1, axis=1), axis=1)
    weight = area ** (1.0 if mode == 0 else 0.65)
    return weight / weight.sum()


def counts(records, mode):
    real = mass(records, mode) * (2048 - len(records))
    n = np.floor(real).astype(int) + 1
    n[np.argsort(n - real, kind="stable")[: 2048 - n.sum()]] += 1
    return n


def encode(model, obs):
    words, trace = model.encode(obs)
    labels, _ = divide(obs)
    cells = raster(obs)
    records = []
    for j, w in enumerate(words):
        box = cells[labels == j]
        records.append(np.r_[box.min(0), box.max(0), w[7]])
    records = np.stack(records)
    target = np.bincount(labels) / len(labels)
    costs = [float(np.abs(mass(records, m) - target).sum()) for m in range(2)]
    mode = int(np.argmin(costs))
    trace.update(decoding_order=canonical(records).tolist(), mass_errors=costs)
    return pack(records, mode), trace


def decode(model, data, mean=False):
    records, mode = unpack(data)
    sizes = counts(records, mode)
    groups = []
    for record, n in zip(records, sizes, strict=True):
        mid, half = frame(record)
        # Retain the axis ordering seen during fitting, without rounding the bounds.
        levels = np.abs(half[:, None] - HALF_EXTENTS).argmin(1)
        perm = order(np.r_[mid, levels])
        normalized = np.empty((n, 3))
        density = model.mean if mean else model.bank[record[-1]]
        normalized[:, perm] = draw(density, n, 4)
        groups.append(mid + half * normalized)
    return np.vstack(groups), np.repeat(np.arange(5), sizes)
