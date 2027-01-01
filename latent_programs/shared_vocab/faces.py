"""Find large coherent surfaces in unclaimed space using a bounded tree of cuts."""

from heapq import heappop, heappush

import cv2
import numpy as np

from .residual import reverse_map, verify_photo

ANGLES = np.arange(16) * np.pi / 16
AXES = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=1).round(7)


def clip(poly, norm, at):
    out = []
    a = poly[-1]
    u = a @ norm - at
    for b in poly:
        v = b @ norm - at
        if (u < 0) != (v < 0):
            out.append(a + (b - a) * (u / (u - v)))
        if v < 0:
            out.append(b)
        a, u = b, v
    return np.array(out)


def cut(poly, k, step):
    normal = AXES[k % 16]
    lo, hi = np.min(poly @ normal), np.max(poly @ normal)
    at = lo + (hi - lo) * step / 32
    return clip(poly, normal, at), clip(poly, -normal, -at)


def divide(xy, values, poly, min_count):
    # One pass over the region per direction. Accumulate 32 intervals and
    # compare the variance explained at each possible cut.
    uv = poly @ AXES.T
    low = uv.min(0)
    span = np.maximum(1.0e-6, uv.max(0) - low)
    bins = np.clip(((xy @ AXES.T - low) * (32 / span)).astype(int), 0, 31)
    bins += 32 * np.arange(16)
    idx = bins.ravel()
    n = len(values)

    def prefix(weight=None):
        return (
            np.bincount(idx, weight, minlength=16 * 32)
            .reshape(16, 32)
            .cumsum(1)[:, :-1]
        )

    left = prefix()
    right = n - left
    improvement = np.zeros_like(left, dtype=float)
    for v in values.T:
        diff = prefix(np.repeat(v - v.mean(), 16))
        improvement += diff * diff
    gain = improvement * n / np.maximum(1, left * right)
    gain[(left < min_count) | (right < min_count)] = 0
    k, j = np.unravel_index(gain.argmax(), gain.shape)
    lower = bins[:, k] <= 32 * k + j
    return float(gain[k, j]), int(k), int(j) + 1, lower


def tree(rgb, source, budget=32, regular=False):
    verify_photo(rgb, source)
    free = reverse_map(source)
    x, y, r, b = source["content_box"]
    u, v, w, h = source["scene_viewport"]
    yy, xx = np.where(free)
    validation = ((xx - x) // 4 + 2 * ((yy - y) // 4)) % 5 == 0
    points = np.column_stack(
        (u + (xx - x + 0.5) * w / (r - x), v + (yy - y + 0.5) * h / (b - y))
    )
    # Standard CIE Lab units. Diagnostic material fits stay outside the code.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[yy, xx].astype(float)
    lab[:, 0] *= 100 / 255
    lab[:, 1:] -= 128
    corners = np.array([[u, v], [u + w, v], [u + w, v + h], [u, v + h]])
    leaves = {}
    cuts = []
    queue = []
    threshold = max(30, int(0.0015 * (r - x) * (b - y)))

    def add(i, ids, poly):
        leaves[i] = ids, poly
        if i >= 2048:
            return
        fit = ids[~validation[ids]]
        if len(fit) < threshold * 2:
            return
        if regular:
            k = int(np.ptp(poly[:, 1]) > np.ptp(poly[:, 0])) * 8
            step = 16
            priority = len(fit)
        else:
            # Cap the working set for the 16-direction search on large inputs.
            # Final membership and material checks still use every original pixel.
            stride = (len(fit) + 32767) // 32768
            sample = fit[::stride]
            priority, k, step, _ = divide(
                points[sample], lab[sample], poly, max(1, threshold // stride)
            )
            priority *= stride
            if priority < 75 * threshold:
                return
        d = poly @ AXES[k]
        boundary = d.min() + np.ptp(d) * step / 32
        left = points[ids] @ AXES[k] < boundary
        keep, other = ids[left], ids[~left]
        if min(len(keep), len(other)) < threshold:
            return
        # Store only one polarity bit. It records which side is lighter.
        a, b = keep[~validation[keep]], other[~validation[other]]
        if not len(a) or not len(b):
            return
        brighter = lab[a, 0].mean() > lab[b, 0].mean()
        heappush(queue, (-priority, i, k + 16 * int(brighter), step, keep, other))

    add(1, np.arange(len(yy)), corners)
    while queue and len(leaves) < budget:
        _, i, k, step, left, right = heappop(queue)
        _, poly = leaves.pop(i)
        low, high = cut(poly, k, step)
        cuts.append([i, k, step])
        add(i * 2, left, low)
        add(i * 2 + 1, right, high)
    return cuts, leaves, points, lab, validation, yy, xx


def agreement(xy, values, fit):
    """Compute Lab residuals against a robust plane fitted on visible samples."""
    extent = np.maximum(np.ptp(xy, 0), 1)
    X = np.column_stack((np.ones(len(xy)), (xy - xy.mean(0)) / extent))
    a = X[fit]
    b = values[fit]
    weights = np.ones(len(a))
    for _ in range(3):
        design = a.T * weights
        params = np.linalg.solve(
            design @ a + np.diag([0, 0.012, 0.012]) * len(a), design @ b
        )
        params[1:] = np.clip(params[1:], [-42, -12, -12], [42, 12, 12])
        params[0] = np.average(b - a[:, 1:] @ params[1:], axis=0, weights=weights)
        weights = np.minimum(
            1, 10 / np.maximum(0.001, np.linalg.norm(b - a @ params, axis=1))
        )
    return np.linalg.norm(values - X @ params, axis=1)


def analyze(rgb, source, budget=32, regular=False, tolerance=12):
    cuts, leaves, xy, lab, val, yy, xx = tree(rgb, source, budget, regular)

    # A split is useful only if it explains more visible samples than a
    # single surface would. Break ties in favor of the shorter description.
    def choose(i, ids, children=(0, ())):
        fit = ~val[ids]
        if i == 1 or fit.sum() < 30:
            return children
        inliers = agreement(xy[ids], lab[ids], fit) <= tolerance
        votes = int(inliers[fit].sum())
        if votes < 0.55 * fit.sum() or votes < children[0]:
            return children
        return votes, ((i, ids[inliers]),)

    nodes = {i: (ids, choose(i, ids)) for i, (ids, _) in leaves.items()}
    for i, _, _ in reversed(cuts):
        a, (na, fa) = nodes.pop(i * 2)
        b, (nb, fb) = nodes.pop(i * 2 + 1)
        ids = np.sort(np.concatenate((a, b)))
        nodes[i] = ids, choose(i, ids, (na + nb, fa + fb))
    cells = []
    accepted = np.zeros(len(yy), bool)
    _, (_, selected) = nodes[1]
    for i, chosen in sorted(selected):
        accepted[chosen] = True
        cells.append((i, yy[chosen], xx[chosen]))
    metrics = {
        "unclaimed": int((~accepted).sum()),
        "held": int(val.sum()),
        "hits": int((val & accepted).sum()),
        "initial": len(yy),
        "cells": len(cells),
        "cuts": len(cuts),
    }
    return cuts, cells, metrics


def spans(ys, xs):
    """Sparse input evidence in source.json only. Rows stay in scan order."""
    breaks = np.flatnonzero((np.diff(ys) != 0) | (np.diff(xs) != 1)) + 1
    first = np.r_[0, breaks]
    last = np.r_[breaks - 1, len(xs) - 1]
    return np.column_stack((ys[first], xs[first], xs[last] + 1)).tolist()


def attach(rgb, latent, source, budget=128):
    """Extend a checked latent and its matching raw source index in place."""
    from .grounding import check_source, fingerprint

    check_source(source, latent)
    if type(budget) is not int or not 2 <= budget <= 256:
        raise ValueError("Surface budget must be 2 to 256")
    structure = latent.get("structure")
    if structure is None or "faces" in structure:
        raise ValueError("Start from an ordinary structural encoding")
    cuts, cells, metrics = analyze(rgb, source, budget)
    if not cells:
        return metrics
    # Keep only subdivisions necessary to locate supported leaves.
    parents = set()
    faces = []
    for i, (node, ys, xs) in enumerate(cells):
        faces.append({"cell": node})
        while node > 1:
            node //= 2
            parents.add(node)
        source["measurements"][f"/structure/faces/{i}"] = {
            "method": "coherent surface",
            "pixels": len(ys),
            "spans": spans(ys, xs),
        }
    structure.update(
        view=source["scene_viewport"][2:],
        cuts=[c for c in cuts if c[0] in parents],
        faces=faces,
    )
    source["latent_sha256"] = fingerprint(latent)
    source.pop("coverage", None)
    return metrics
