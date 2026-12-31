"""Withhold a 4x4 tile and predict it only from visible rings and independent donors."""

from functools import lru_cache

import numpy as np

SIZE = 4
N = 8
XY = np.indices((N, N)).reshape(2, -1).T
IN = ((XY >= 2) & (XY < 6)).all(1)
CORE = XY[IN]
RIM = XY[~IN]
K = 12
SHRINK = 0.55


@lru_cache
def harmonic():
    # Solve once for the Dirichlet extension from the visible sites.
    neighbours = (abs(CORE[:, None] - XY).sum(2) == 1).astype(float)
    return np.linalg.solve(
        4 * np.eye(16) - neighbours[:, IN], neighbours[:, ~IN]
    ).astype("f")


def grid(shape):
    return np.indices((shape[0] - 7, shape[1] - 7)).reshape(2, -1).T + 2


def cells(field, pts, xy):
    y, x = (pts[:, None] + xy - 2).transpose(2, 0, 1)
    return field[y, x]


def flip_codes(x, flip):
    rev = np.where(flip, x * -1 + 7, x)
    return (rev[:, 0] * 8 + rev[:, 1]).argsort()


FLIPS = ((False, False), (False, True), (True, False), (True, True))
R = np.stack([flip_codes(RIM, f) for f in FLIPS])
C = np.stack([flip_codes(CORE, f) for f in FLIPS])


def keys(pixels):
    x = pixels.astype("f")
    centered = x - x.mean(1, keepdims=True)
    spread = np.sqrt((centered**2).mean((1, 2), keepdims=True) + 1.8**2)
    return ((centered + 0.16 * x) / spread**0.72).reshape(len(x), -1)


def search(rgb, points, *, direct=False):
    """Coordinates refer to the top left of the gap. Source and destination use y,x."""
    sites = grid(rgb.shape)
    points = np.asarray(points, int)
    if np.any(points < 2) or np.any(points + 6 > np.array(rgb.shape[:2])):
        raise ValueError("The whole ring must fit on the grid")
    windows = cells(rgb, sites, RIM)
    source = keys(windows).reshape(len(sites), 48, -1)
    query = keys(cells(rgb, points, RIM))
    candidates = np.concatenate([source[:, r].reshape(len(sites), -1) for r in R])
    cost = (
        (candidates**2).sum(1)[None, :]
        - 2 * (query @ candidates.T)
        + (query**2).sum(1)[:, None]
    )
    valid = (np.abs(points[:, None] - sites) >= 6).any(2)
    cost = cost.reshape(len(points), len(FLIPS), len(sites))
    cost = np.where(valid[:, None], np.maximum(0, cost), np.inf)

    def pick(d):
        # At most one transformed match from each independent location.
        transform = d.argmin(1)
        best = d.min(1)
        ix = best.argsort(1, kind="stable")[:, :K]
        values = np.take_along_axis(best, ix, axis=1)
        modes = np.take_along_axis(transform, ix, axis=1)
        assert np.isfinite(values).all()
        temp = 0.22 * values[:, :1] + 1.0
        weight = np.exp(-(values - values[:, :1]) / temp)
        weight /= weight.sum(1, keepdims=True)
        return sites[ix], modes, weight

    result = pick(cost)
    return [result, pick(cost[:, :1])] if direct else result


def predict(field, points, links, limit):
    rim = cells(field, points, RIM).astype("f")
    base = harmonic() @ rim
    locations, flips, weights = links
    q = locations.reshape(-1, 2)
    delta = cells(field, q, CORE) - harmonic() @ cells(field, q, RIM).astype("f")
    aligned = delta[np.arange(len(q))[:, None], C[flips.ravel()]]
    estimate = np.einsum("ij,ijkc->ikc", weights, aligned.reshape(*flips.shape, 16, -1))
    return np.stack(
        [base, base + SHRINK * estimate[:, ::-1], base + SHRINK * estimate]
    ).clip(0, limit)
