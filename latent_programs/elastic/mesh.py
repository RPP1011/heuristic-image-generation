"""Represent shape as one shared lattice. Export explicit quantized corner edits."""

import numpy as np

PITCH, SIDE, Q = 12, 192, 64
RHO = 0.74
LIMIT = PITCH * RHO / np.sqrt(2)
DRAWS = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]
)
VERTICES = np.moveaxis(np.indices((49, 49))[::-1], 0, -1) * 4
ORDER = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


def bound(x):
    """Upper bound on the spatial Lipschitz constant for each field, per lattice unit."""
    return np.sqrt(2) * np.maximum(
        *[
            np.linalg.norm(np.diff(x, axis=a), axis=-1).max(axis=(-2, -1))
            for a in (-2, -3)
        ]
    )


def project(values):
    """Alternating projections of disjoint edge sets, with a final uniform safety margin."""
    u = np.array(values, dtype=float)
    limit = LIMIT - np.sqrt(2) / Q
    for _ in range(32):
        for axis in (-2, -3):
            v = np.moveaxis(u, axis, -2)
            for k in (0, 1):
                a, b = v[..., k:-1:2, :], v[..., k + 1 :: 2, :]
                d = b - a
                change = d * (
                    0.5
                    * np.maximum(
                        0,
                        1
                        - limit
                        / np.maximum(1e-9, np.linalg.norm(d, axis=-1, keepdims=True)),
                    )
                )
                a += change
                b -= change
        if (bound(u) < np.sqrt(2) * limit + 1e-4).all():
            break
    mean = u.mean(axis=(-3, -2), keepdims=True)
    factor = np.minimum(1, limit * np.sqrt(2) / np.maximum(bound(u), 1e-9))
    u = mean + (u - mean) * factor[..., None, None, None]
    assert np.max(abs(u) * Q) < 32767
    result = np.rint(Q * u).astype("int16")
    assert (bound(result.astype(float) / Q) <= PITCH * RHO).all()
    return result


def evaluate(nodes, xy):
    """Bilinear extension of a displacement, in pixel-edge coordinates."""
    x, y = np.moveaxis(xy / PITCH, -1, 0)
    i, j = np.minimum([x, y], SIDE // PITCH - 1).astype(int)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    a = nodes[j, i] * (1 - fx) + nodes[j, i + 1] * fx
    b = nodes[j + 1, i] * (1 - fx) + nodes[j + 1, i + 1] * fx
    return a * (1 - fy) + b * fy


def lattice(nodes, mix):
    mix = np.asarray(mix, float)
    if (
        mix.shape != (3,)
        or not np.isfinite(mix).all()
        or np.min(mix) < 0
        or abs(mix.sum() - 1) > 1e-8
    ):
        raise ValueError("Use three nonnegative weights summing to one")
    field = np.einsum("i,i...->...", mix, nodes) / Q
    # Each original four-pixel primitive stores corner offsets in hundredths.
    return np.rint(np.round(evaluate(field, VERTICES) * 25, 9)).astype("i4")


def faces(grid, sites):
    y, x = sites.T
    return grid[y[:, None] + ORDER[:, 1], x[:, None] + ORDER[:, 0]]


def bend(group, sites, offsets):
    """The very same rounded vertex is reused by all incident cells."""
    corners = faces(offsets, sites)
    shift = np.rint(corners.mean(1) / 25).astype("i4")
    residual = corners - 25 * shift[:, None, :]
    assert abs(residual).max() <= 100
    for p, (x, y), warp in zip(
        group["parts"], shift.tolist(), residual.tolist(), strict=True
    ):
        p["x"] += x
        p["y"] += y
        p["warp"] = warp
