"""Select discrete scene tokens using only moments and cross-cell constraints."""

from functools import lru_cache

import numpy as np

from codec import GAIN
from confluence.code import book

# Four columns of the unnormalized Haar basis. Sites go TL, TR, BL, BR.
HAAR = np.array([[1, -1, -1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, 1, 1, 1]], float)
CUTS = (GAIN[:-1] + GAIN[1:]) / 2
STRIDE = 64
LAMBDA = 0.24
TAIL = 24.0


@lru_cache(1)
def dictionary():
    a = book().astype(float).reshape(256, 4, 4)
    # Group the four quadrants of each 4 by 4 atom. No test image involved.
    parts = a.reshape(256, 2, 2, 2, 2).transpose(0, 1, 3, 2, 4).reshape(256, 4, 4)
    coeff = parts @ HAAR / 4
    edges = np.stack([a[:, :, 0], a[:, :, -1], a[:, 0, :], a[:, -1, :]], 1).mean(2)
    return coeff, edges


def quadrants(x):
    return x.reshape(64, 2, 64, 2, -1).transpose(0, 2, 1, 3, 4).reshape(4096, 4, -1)


def projection(x, fine):
    # Coarse colors use RGB5 units. Fine signed luminance is in 0..255 units.
    cells = quadrants(x)
    centers = cells.mean(1)
    levels = (cells - centers[:, None]).mean(2) * (255 / 31)
    moments = np.concatenate([levels[..., None], quadrants(fine)], 2)
    atoms, _ = dictionary()
    response = moments.reshape(4096, 16) @ atoms.reshape(256, 16).T / 4
    return centers, levels, response


@lru_cache(1)
def neighbors():
    y, x = np.indices((64, 64)).reshape(2, -1)
    adjacent = np.stack([x > 0, x < 63, y > 0, y < 63], 1)
    ids = np.where(adjacent, np.arange(4096)[:, None] + [-1, 1, -64, 64], 0)
    colors = [np.where((x + y) % 2 == i)[0] for i in (0, 1)]
    return adjacent, ids, colors


def boundary(centers, levels, dc):
    # The half distance from each moment center to the next pixel center
    # predicts the luminance change across the edge.
    valid, ids, _ = neighbors()
    side = np.stack(
        [
            levels[:, (0, 2)].mean(1),
            levels[:, (1, 3)].mean(1),
            levels[:, :2].mean(1),
            levels[:, 2:].mean(1),
        ],
        1,
    )
    side += centers.mean(1, keepdims=True) * 255 / 31
    delta = side - side[ids, [1, 0, 3, 2]]
    mean = dc.mean(1) * 255 / 31
    target = 0.5 * delta - (mean[:, None] - mean[ids])
    w = LAMBDA * valid / (1 + (delta / TAIL) ** 2)
    return w, target


def objective(response, index, strength, w, target):
    _, edges = dictionary()
    _, ids, _ = neighbors()
    slope = edges[index] * GAIN[strength, None]
    error = slope - slope[ids, [1, 0, 3, 2]] - target
    amp = GAIN[strength].astype(float)
    # The omitted constant is common to all choices. Each edge counts once.
    return float(
        np.sum(amp**2 - 2 * amp * response[np.arange(len(index)), index])
        + 0.5 * np.sum(w * error**2)
    )


def optimize(response, index, strength, w, target, trace=None):
    _, edge = dictionary()
    _, ids, chess = neighbors()
    if trace is not None:
        trace.append(objective(response, index, strength, w, target))
    # The unary cost for each atom is quadratic in gain. With adjacent
    # tokens fixed, the closest legal gain to its stationary point is exact.
    for _ in range(2):
        for cells in chess:
            near = ids[cells]
            diff = (
                target[cells] + edge[index[near], [1, 0, 3, 2]] * GAIN[strength[near]]
            )
            v = response[cells] + (w[cells] * diff) @ edge.T
            q = 1 + w[cells] @ (edge**2).T
            bins = np.searchsorted(CUTS, v / q, side="right")
            amp = GAIN[bins]
            best = ((q * amp - 2 * v) * amp).argmin(1)
            index[cells] = best
            strength[cells] = bins[np.arange(len(cells)), best]
            if trace is not None:
                trace.append(objective(response, index, strength, w, target))


def quantize(x, fine, *, linked=False, trace=None):
    centers, levels, response = projection(x, fine)
    dc = np.rint(centers).clip(0, 31)
    index = response.argmax(1)
    strength = np.digitize(response.max(1), CUTS)
    if linked:
        optimize(response, index, strength, *boundary(centers, levels, dc), trace)
    return np.column_stack([dc, index, strength]).astype("u1").reshape(64, 64, 5)
