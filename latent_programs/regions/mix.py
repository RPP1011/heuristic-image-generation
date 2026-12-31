"""Discrete region grafts, independent of the text-to-image compilation path.

Example:
    code, packed, trace = mix(model, "chair", side="bottom")
    # code and packed have the host's shape and use the same bank format.
    recovered, same_mask = replay(model, trace)

The part is specified by a side and a desired fraction of the visible area.
No semantic part labels are inferred. Every output cell is copied intact from
one named source. The silhouette and partially covered cell boundaries remain
the host's. No pixel decoding, opacity blending or new dictionary fit occurs.
"""

import numpy as np

SIDES = ("top", "bottom", "left", "right")


def _region(bank, key):
    code = bank[f"c{key}"]
    h, w = code.shape[:2]
    packed = bank[f"m{key}"]
    cover = np.unpackbits(packed).reshape(h, 4, w, 4).mean((1, 3))
    if not cover.any():
        raise ValueError(f"empty silhouette for annotation {key}")
    return code, packed, cover


def _oriented(a, side):
    if side in ("left", "right"):
        a = a.swapaxes(0, 1)
    if side in ("bottom", "right"):
        a = a[::-1]
    return a


def _profiles(alpha):
    # Sample the foreground profile on a fixed transverse coordinate system.
    rows = np.flatnonzero(alpha.any(axis=1))
    lines = alpha[rows]
    columns = ((np.arange(24) + 0.5) * alpha.shape[1] / 24).astype(int)
    return rows, lines[:, columns]


def _align(host, donor):
    """Monotone minimum-cost matching of nonempty silhouette cross sections."""
    hr, hp = _profiles(host)
    dr, dp = _profiles(donor)
    n, m = len(hr), len(dr)
    error = np.abs(hp[:, None, :] - dp[None, :, :]).mean(axis=2)
    offset = (hr[:, None] + 0.5) / len(host) - (dr[None, :] + 0.5) / len(donor)
    cost = error + 3 * offset**2
    # Match each host section once. Penalize abrupt changes in sampling rate.
    step = np.arange(m)[None, :] - np.arange(m)[:, None]
    penalty = np.where(step >= 0, 0.05 * ((step - m / n) / max(m / n, 1)) ** 2, np.inf)
    path = np.zeros((n, m), dtype=int)
    scores = cost[0]
    for i in range(1, n):
        candidates = scores[:, None] + penalty
        path[i] = candidates.argmin(axis=0)
        scores = cost[i] + candidates.min(axis=0)
    route = [int(scores.argmin())]
    for i in range(n - 1, 0, -1):
        route.append(path[i, route[-1]])
    route = route[::-1]
    aspect = np.log((host.shape[0] * donor.shape[1]) / (donor.shape[0] * host.shape[1]))
    return hr, dr[route], float(scores.min() / n + 0.1 * aspect**2)


def _correspond(host, donor, hr, dr):
    """Map local foreground mass quantiles without borrowing background cells."""
    row = np.zeros(host.shape, dtype=int)
    col = np.zeros_like(row)
    for i, k in zip(hr, dr):
        source = donor[k]
        target = host[i]
        a = np.flatnonzero(target)
        b = np.flatnonzero(source)
        quantile = (target.cumsum() - target * 0.5)[a] / target.sum()
        pick = np.searchsorted(source[b].cumsum() / source.sum(), quantile)
        row[i, a] = k
        col[i, a] = b[pick]
    return row, col


def _seam(host, aligned, alpha, fraction):
    """Find a connected seam between rows. First and last rows cannot swap sides."""
    occupied = np.flatnonzero(alpha.any(axis=1))
    if len(occupied) < 2:
        raise ValueError("choose a side with at least two occupied cross sections")
    # Cost is the jump across the new boundary plus a penalty for splitting
    # a strong detail cell. An empty margin is inexpensive to cross.
    upper = aligned[:-1].astype(float)
    lower = host[1:].astype(float)
    jump = np.abs(upper[..., :3] - lower[..., :3]).mean(axis=-1) / 31
    texture = (upper[..., 4] + lower[..., 4]) / 30
    cost = (0.04 + jump + 0.16 * texture) * np.minimum(alpha[1:], alpha[:-1])
    cuts = np.arange(occupied[0] + 1, occupied[-1] + 1)
    target = alpha.sum(1).cumsum()[cuts - 1] / alpha.sum()
    cost = cost[cuts - 1] + 5 * (target[:, None] - fraction) ** 2
    step = np.abs(cuts[:, None] - cuts[None, :])
    penalty = np.where(step <= 1, 0.20 * step, np.inf)
    back = np.zeros(cost.shape, dtype=int)
    scores = cost[:, 0]
    for j in range(1, cost.shape[1]):
        options = scores[:, None] + penalty
        back[:, j] = options.argmin(axis=0)
        scores = cost[:, j] + options.min(axis=0)
    path = [int(scores.argmin())]
    for j in range(cost.shape[1] - 1, 0, -1):
        path.append(back[path[-1], j])
    return cuts[path[::-1]]


def _sources(model, label, host, donor):
    rows = model.classes[label]
    by_id = {int(r["annotation"]): r for r in rows}
    if host is None:
        host = next((k for k in by_id if k != donor), None)
    if host not in by_id or (donor is not None and donor not in by_id):
        raise ValueError("annotations must belong to the requested category")
    choices = [k for k in by_id if k != host and (donor is None or donor == k)]
    if not choices:
        raise ValueError("need two distinct annotations within the same category")
    return int(host), choices, by_id


def mix(model, label, host=None, donor=None, side="top", fraction=0.4):
    """Return (uint8 codes, packed host silhouette, JSON-safe provenance).

    Host and donor are annotation IDs. By default use the first atlas entry
    and the remaining entry with the closest aligned silhouette. The seam
    may move away from the requested fraction in search of a cleaner join.
    """
    if side not in SIDES or not 0 < fraction < 1:
        raise ValueError("choose a valid side and a fraction strictly between 0 and 1")
    host, choices, by_id = _sources(model, label, host, donor)
    grid, packed, alpha = _region(model.bank, host)
    a = _oriented(alpha, side)
    candidates = []
    for key in choices:
        other, _, cover = _region(model.bank, key)
        b = _oriented(cover, side)
        hr, dr, score = _align(a, b)
        candidates.append((score, key, other, b, hr, dr))
    score, key, other, b, hr, dr = min(candidates, key=lambda x: x[0])
    coords = _correspond(a, b, hr, dr)
    mapped = _oriented(other, side)[coords]
    seam = _seam(_oriented(grid, side), mapped, a, fraction)
    graft = (np.arange(len(a))[:, None] < seam) & (a > 0)
    # Invert the orientation via the same views on coordinate grids. Pattern
    # orientation itself is unchanged, including for bottom and right grafts.
    hy, hx = (_oriented(x, side)[graft] for x in np.indices(alpha.shape))
    dy, dx = (_oriented(x, side)[coords][graft] for x in np.indices(other.shape[:2]))
    out = grid.copy()
    out[hy, hx] = other[dy, dx]
    trace = {
        "label": label,
        "host": host,
        "donor": key,
        "host_image": int(by_id[host]["image"]),
        "donor_image": int(by_id[key]["image"]),
        "side": side,
        "fraction": float(fraction),
        "actual_fraction": float(a[graft].sum() / a.sum()),
        "alignment_cost": score,
        "sections": np.column_stack((hr, dr)).tolist(),
        "seam": seam.tolist(),
        "cells": np.column_stack((hy, hx, dy, dx)).tolist(),
    }
    return out, packed.copy(), trace


def replay(model, trace):
    """Replay exact cell transfers [host_y, host_x, donor_y, donor_x]."""
    host, donor = trace["host"], trace["donor"]
    _sources(model, trace["label"], host, donor)
    grid, packed, alpha = _region(model.bank, host)
    other, _, cover = _region(model.bank, donor)
    cells = np.asarray(trace["cells"])
    if cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype.kind not in "iu":
        raise ValueError("expected a table of integer cell indices")
    if (cells < 0).any() or (cells >= (*alpha.shape, *cover.shape)).any():
        raise ValueError("transfer outside an exemplar")
    hy, hx, dy, dx = cells.T
    if not (alpha[hy, hx].all() and cover[dy, dx].all()):
        raise ValueError("transfer includes a hidden cell")
    out = grid.copy()
    out[hy, hx] = other[dy, dx]
    return out, packed.copy()
