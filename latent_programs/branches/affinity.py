"""Self-supervised seam statistics. Compare neighbors against distant cells in the same photo."""

from pathlib import Path

import numpy as np

from codec import GAIN, heldout

PATH = Path("run/branch_affinity.npz")
DIMS = (10, 10, 6, 6)
EDGES = (0.5, 1.0, 1.5, 2.3, 3.5, 5, 7, 10, 15)


def features(a, b, book, vertical):
    # Brightness is in 5-bit units, detail lookup in linear 8-bit units.
    def strips(cell):
        tile = (
            book[cell[:, 3]].reshape(-1, 4, 4)
            * GAIN[cell[:, 4], None, None]
            * (31 / 255)
        )
        tile = np.where(vertical[:, None, None], tile.transpose(0, 2, 1), tile)
        return tile

    x, y = strips(a), strips(b)
    dc = a[:, :3].astype(float) - b[:, :3]
    color = np.sqrt((dc**2).mean(1))
    delta = x[:, :, 3] - y[:, :, 0]
    seam = np.sqrt(((dc[:, None, :] + delta[:, :, None]) ** 2).mean((1, 2)))
    ga, gb = GAIN[a[:, 4]], GAIN[b[:, 4]]
    level = np.maximum(ga, gb)
    ratio = (1 + np.minimum(ga, gb)) / (1 + level)
    return np.ravel_multi_index(
        (
            np.searchsorted(EDGES, color),
            np.searchsorted(EDGES, seam),
            np.searchsorted([2, 5, 12, 25, 55], level),
            np.searchsorted([0.09, 0.2, 0.4, 0.6, 0.85], ratio),
        ),
        DIMS,
    )


def estimate(pos, neg):
    """Smoothed posterior with coarse RGB backoff, equal class priors."""
    p, n = [z.reshape(DIMS).sum((1, 2, 3)) for z in [pos, neg]]
    distant = (n + 1) / (p + n + 2)
    return distant, (neg + 64 * np.repeat(distant, np.prod(DIMS[1:]))) / (
        pos + neg + 64
    )


def train(grids, book):
    rng = np.random.default_rng(41811)
    totals = np.zeros((2, np.prod(DIMS)), np.int64)
    for start in range(0, len(grids), 128):
        g = grids[start : start + 128].reshape(-1, 1024, 5)
        count = len(g) * 160
        image = np.arange(count) // 160
        vertical = rng.random(count) < 0.5
        y = rng.integers(0, 32 - vertical)
        x = rng.integers(0, 31 + vertical)
        first = y * 32 + x
        close = first + np.where(vertical, 32, 1)
        # Translate one coordinate on a ring by 6..26 cells, leaving the other unchanged.
        step = rng.integers(6, 27, count)
        far = np.where(vertical, 32 * ((y + step) % 32) + x, 32 * y + (x + step) % 32)
        for k, other in enumerate([close, far]):
            key = features(g[image, first], g[image, other], book, vertical)
            totals[k] += np.bincount(key, minlength=totals.shape[1])
    color, full = estimate(*totals)
    return {"color": color, "full": full, "counts": totals}


def costs(grid, book, parameters, mode):
    h, w = grid.shape[:2]
    ids = np.arange(h * w).reshape(h, w)
    i = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    j = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    cells = grid.reshape(-1, 5)
    index = features(cells[i], cells[j], book, j - i == w)
    if mode == "color":
        index = index // np.prod(DIMS[1:])
    # Monotone negative log probability of being a natural neighbor.
    energy = -np.log1p(-parameters[mode][index])
    return i, j, energy


if __name__ == "__main__":
    data = np.load("cache/scenery/samples.npz")
    keep = ~heldout(data["ids"])
    params = train(data["grids"][keep], np.load("run/book.npy"))
    np.savez_compressed(PATH, **params)
    print(keep.sum(), params["counts"].sum(1), params["color"])
