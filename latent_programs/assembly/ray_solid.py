"""A geometry-only comparison that retains the entire six-view shell.

Use world XYZ order throughout. Values above the mesh level are inside.
The field is a truncated, approximate signed distance in lattice units, not
a calibrated metric SDF. No learned dictionary or object class enters it.
"""

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .observe import N, raster


def _inputs(obs, sub):
    obs = np.asarray(obs, dtype=float)
    if obs.ndim != 2 or obs.shape[1] != 3 or not len(obs) or not np.isfinite(obs).all():
        raise ValueError("expected nonempty finite N x 3 shell")
    if not isinstance(sub, (int, np.integer)) or sub < 1:
        raise ValueError("expected a positive integer subdivision")
    hits = np.zeros((N, N, N), dtype=bool)
    hits[tuple(raster(obs).T)] = True
    return hits


def _sample(volume, sub):
    x = (np.arange(N * sub) + 0.5) / sub - 0.5
    return map_coordinates(
        volume, np.meshgrid(x, x, x, indexing="ij"), order=1, mode="nearest"
    )


def blurred(obs, sub, sigma=0.72):
    """Peak-normalized shell. Default smoothing matches observe.fields."""
    hits = _inputs(obs, sub)
    smooth = gaussian_filter(hits.astype("f"), sigma, mode="constant")
    return _sample(smooth / smooth.max(), sub)


def _interior(hits, sub):
    # A missing ray is unknown. Require support behind the front return and
    # ahead of the back return from multiple directions before adding volume.
    votes = np.zeros_like(hits, dtype="f")
    for axis in range(3):
        front = np.maximum.accumulate(hits, axis=axis)
        back = np.flip(
            np.maximum.accumulate(np.flip(hits, axis=axis), axis=axis), axis=axis
        )
        votes += front & back & ~hits
    votes = gaussian_filter(votes, 0.7, mode="constant")
    return _sample(votes, sub) - 1.5


def _tangents(p):
    """Local covariance in one-cell Gaussian neighborhoods."""
    d, ids = cKDTree(p).query(p, k=np.arange(1, min(12, len(p)) + 1))
    weight = np.exp(-0.5 * d**2)
    weight /= weight.sum(axis=1, keepdims=True)
    neighbors = p[ids]
    center = (weight[:, :, None] * neighbors).sum(axis=1)
    delta = neighbors - center[:, None, :]
    cov = (delta * weight[:, :, None]).transpose(0, 2, 1) @ delta
    eig, frame = np.linalg.eigh(cov)
    # A line or an isolated hit lacks a second long tangent direction.
    # Blend toward a small sphere along unresolved axes.
    radius = 0.38 + 0.87 * np.clip(eig / 0.50, 0, 1)
    # Retain isolated hits also on even subdivisions that skip the cell center.
    radius[eig[:, -1] < 0.05] = 0.5
    # Pull toward the local plane only across the estimated normal.
    normal = frame[:, :, 0]
    offset = ((center - p) * normal).sum(1).clip(-0.4, 0.4)
    return normal * offset[:, None], frame / radius[:, None, :]


def field(obs, sub):
    """Build an implicit solid directly from occupied depth cells on a 32³ rig."""
    hits = _inputs(obs, sub)
    p = np.argwhere(hits)
    offset, metric = _tangents(p)
    sdf = _interior(hits, sub)
    # Union compact ellipsoidal surfels across nearby subcell centers.
    span = 2 * sub
    axes = np.arange(-span, span + sub)
    idx = np.stack(np.meshgrid(axes, axes, axes, indexing="ij"), -1).reshape(-1, 3)
    delta = (idx + 0.5) / sub - 0.5
    for origin, shift, basis in zip(p * sub, offset, metric, strict=True):
        q = (delta - shift) @ basis
        value = 1 - np.sqrt(np.einsum("ij,ij->i", q, q))
        cells = origin + idx
        keep = (value > -1) & ((cells >= 0) & (cells < len(sdf))).all(1)
        dst = tuple(cells[keep].T)
        sdf[dst] = np.maximum(sdf[dst], value[keep])
    sdf = gaussian_filter(sdf, 0.15 * sub, mode="nearest")
    closed = binary_fill_holes(sdf > 0)
    sdf[closed & (sdf <= 0)] = 1
    return (0.2 * (1 + np.clip(sdf, -1, 1))).astype("f")


def main():
    """Compare against two simple shell controls on validation identities only."""
    import trimesh

    from .bench import cohort, shape
    from .mesh import skin
    from .range_study import halves
    from .rotate_data import shell

    rows = {"blurred": [], "thin": [], "field": []}
    sub = 3
    for i, p in cohort("val", 24):
        first, second = halves(i)
        obs = shell(p[first])
        for key, grid in (
            ("blurred", blurred(obs, sub)),
            ("thin", blurred(obs, sub, 0.45)),
            ("field", field(obs, sub)),
        ):
            mesh = skin(grid, np.zeros(3), sub)
            xyz, _ = trimesh.sample.sample_surface(mesh, 2048, seed=3923 + i)
            rows[key].append(
                {
                    **shape(p[second], xyz),
                    "bodies": mesh.body_count,
                    "single": mesh.body_count == 1,
                }
            )
    for name, cases in rows.items():
        means = {k: float(np.mean([r[k] for r in cases])) for k in cases[0]}
        print(name, means)
        if name != "field":
            wins = [
                sum(
                    (a[k] - b[k]) * direction > 0
                    for a, b in zip(rows["field"], cases, strict=True)
                )
                for k, direction in (("distance", -1), ("f1", 1))
            ]
            print("field wins by distance and F1", wins)


if __name__ == "__main__":
    main()
