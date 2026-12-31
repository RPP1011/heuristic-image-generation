"""Refresh five-bit evidence after recalibration, using only source scene codes."""

import numpy as np
from scipy.spatial import cKDTree

from .program import colors


def _agreement(cloud, origin, radius, cams, ids):
    """Score local matches once per independent source, never within one view."""
    xyz = cloud[:, :3].astype(float)
    rgb = colors(cloud).astype(float)
    source = cloud[:, 5] >> 5
    centers = np.stack([c.center for c in cams])
    world = np.asarray(origin) + (xyz[ids] - 127.5) * (radius / 128)
    rays = centers[None] - world[:, None]
    rays /= np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-9)
    own = rays[np.arange(len(ids)), source[ids]]
    angle = np.linalg.norm(rays - own[:, None], axis=2)
    votes = np.zeros((len(ids), 8))
    for j in range(8):
        bank = np.flatnonzero(source == j)
        rows = np.flatnonzero(source[ids] != j)
        if not len(bank) or not len(rows):
            continue
        # Search a handful of neighbors so a depth edge can still have a
        # matching color just beyond the geometrically closest sample.
        query = ids[rows]
        dist, indices = cKDTree(xyz[bank]).query(
            xyz[query], k=6, distance_upper_bound=7
        )
        neighbors = bank[np.minimum(indices, len(bank) - 1)]
        error = np.abs(rgb[neighbors] - rgb[query, None]).mean(2)
        fit = np.exp(-0.5 * ((dist / 2.5) ** 2 + (error / 4) ** 2))
        # Almost coincident cameras add little parallax. Opposite sides
        # can see distinct faces on the same thin surface.
        chord = angle[rows, j]
        leverage = np.minimum(1, chord / 0.15) * np.clip(2 - chord, 0, 1)
        votes[rows, j] = fit.max(1) * leverage
    # Preserve credit for a single corroborating view near silhouettes.
    best = np.sort(votes, axis=1)[:, -2:]
    return 0.65 * best[:, 1] + 0.35 * best[:, 0]


def confidence(cloud, origin, radius, cams, quality, shifts, *, all_points=False):
    """Return an independent uint8 cloud and a JSON summary of the confidence update.

    quality comes directly from arc_track.solve, zero when untracked. shifts
    are Euclidean displacements in grid cells. By default leave stationary
    codes untouched. all_points=True checks stationary samples as well.
    """
    cloud = np.asarray(cloud)
    quality, shifts = np.asarray(quality, float), np.asarray(shifts, float)
    if cloud.ndim != 2 or cloud.shape[1] != 6 or cloud.dtype != np.uint8:
        raise ValueError("expected N x 6 byte codes")
    if len(cams) != 8 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("expected eight cameras and a positive radius")
    for values in (quality, shifts):
        if (
            values.shape != (len(cloud),)
            or not (np.isfinite(values) & (values >= 0)).all()
        ):
            raise ValueError("expected nonnegative finite per-code quality and shifts")
    updated = cloud.copy()
    ids = np.arange(len(cloud)) if all_points else np.flatnonzero(shifts > 0)
    trace = {"all_points": bool(all_points), "checked": len(ids), "changed": 0}
    if not len(ids):
        return updated, trace
    prior = (cloud[ids, 5] & 31).astype(float) / 31
    agreement = _agreement(cloud, origin, radius, cams, ids)
    # Quality is parallax divided by residual, roughly inverse relative
    # depth uncertainty. At 32 the corresponding scale is four cells.
    track = quality[ids] / (quality[ids] + 32)
    # A good track alone can support a single-view point, but reserve high
    # confidence for a matching stereo observation. Keep the 0..1 scale.
    evidence = 0.08 + 0.60 * agreement + 0.32 * track
    # Fade the old estimate beyond a 3-cell displacement. Retain half of
    # the old estimate at zero shift when refreshing the whole cloud.
    carry = 0.5 / (1 + (shifts[ids] / 3) ** 2)
    result = carry * prior + (1 - carry) * evidence
    bits = np.rint(31 * result).clip(0, 31).astype(np.uint8)
    trace.update(
        changed=int(np.sum(bits != (cloud[ids, 5] & 31))),
        before=float(prior.mean()),
        after=float(bits.mean() / 31),
        agreement=float(agreement.mean()),
        track=float(track.mean()),
    )
    updated[ids, 5] = (cloud[ids, 5] & 224) | bits
    return updated, trace
