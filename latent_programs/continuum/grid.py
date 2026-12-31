"""One canvas, sampled coarse to fine. Each rule distributes a color contrast over four children."""

import numpy as np

FEATURES = [
    "luma",
    "red-green",
    "blue-green",
    "row",
    "column",
    "dx",
    "dy",
    "curvature",
    "diagonal",
    "range",
    "from north",
    "from west",
    "north slope",
    "west slope",
]


def reduce(fine):
    b, h, w, c = fine.shape
    return fine.reshape(b, h // 2, 2, w // 2, 2, c).mean((2, 4))


def features(coarse, fine, y, x):
    """Inputs have shape B,H,W,3. Index vectors select one parent per image."""
    idx = np.arange(len(coarse))
    n = coarse.shape[1]

    def level(dy, dx):
        return coarse[idx, (y + dy).clip(0, n - 1), (x + dx).clip(0, n - 1)].mean(1)

    r, g, b = coarse[idx, y, x].T
    center = level(0, 0)
    u, d, l, t = level(-1, 0), level(1, 0), level(0, -1), level(0, 1)
    diag = level(1, 1) + level(-1, -1) - level(1, -1) - level(-1, 1)

    # The two nearest children in each previously sampled neighbor.
    def detail(dy, dx):
        return fine[idx, (2 * y + dy).clip(min=0), (2 * x + dx).clip(min=0)].mean(1)

    a, bottom = detail(-1, 0), detail(-1, 1)
    c, e = detail(0, -1), detail(1, -1)
    return np.stack(
        [
            center,
            r - g,
            b - g,
            y / (n - 1),
            x / (n - 1),
            t - l,
            d - u,
            (u + d + l + t) / 4 - center,
            diag,
            np.ptp([u, d, l, t, center], axis=0),
            np.where(y > 0, (a + bottom) / 2 - u, 0),
            np.where(x > 0, (c + e) / 2 - l, 0),
            np.where(y > 0, bottom - a, 0),
            np.where(x > 0, e - c, 0),
        ],
        axis=1,
    ).astype("f")


def leaves(tree, values):
    nodes = np.zeros(len(values), int)
    while True:
        live = np.flatnonzero(tree["left"][nodes] != -1)
        if not len(live):
            return nodes
        here = nodes[live]
        hit = values[live, tree["feature"][here]] <= tree["threshold"][here]
        nodes[live] = np.where(hit, tree["left"][here], tree["right"][here])


def expand(coarse, w, rng, forced=None):
    # Wavefront order. All children above or to the left have been resolved.
    n = len(coarse)
    fine = np.zeros((2 * n, 2 * n, 3), np.float32)
    program = np.zeros((n, n), int)
    for diagonal in range(2 * n - 1):
        y = np.arange(max(0, diagonal - n + 1), min(diagonal + 1, n))
        x = diagonal - y
        z = features(
            np.broadcast_to(coarse, (len(y), *coarse.shape)),
            np.broadcast_to(fine, (len(y), *fine.shape)),
            y,
            x,
        )
        p = w["p"][leaves(w, z)]
        idx = (
            (rng.random(len(y))[:, None] > p.cumsum(1)).sum(1).clip(max=p.shape[1] - 1)
        )
        if forced is not None:
            idx = np.where(forced[y, x] >= 0, forced[y, x], idx)
        program[y, x] = idx
        vals = coarse[y, x, None, :] + w["centers"][idx].reshape(-1, 4, 3)
        for t in range(4):
            fine[2 * y + t // 2, 2 * x + t % 2] = vals[:, t].clip(0, 31)
    return fine, program
