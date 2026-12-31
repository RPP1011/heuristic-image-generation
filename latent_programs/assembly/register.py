"""Register two unlabelled point clouds at fixed origin and scale.

Row vectors transform as source @ R. The cost is the average of the two
directed mean Euclidean nearest-point distances, in original length units.
A small candidate gap warns of possible symmetry. A large gap does not
prove the orientation correct, since both PCA and ICP can miss the basin.
"""

from itertools import permutations, product

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _proper_orders():
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            p = np.eye(3)[:, perm] * signs
            if np.linalg.det(p) > 0:
                yield p


_ORDERS = np.stack(list(_proper_orders()))


def _axes(points):
    # Center only to estimate the axes. Never translate the actual clouds.
    x = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(x.T @ x)
    basis = vectors[:, ::-1].copy()
    v = x @ basis
    rms = np.sqrt(np.mean(v**2, axis=0))
    skew = np.mean((v / np.maximum(rms, rms.max() * 1e-12)) ** 3, axis=0)
    basis[:, skew < 0] *= -1
    if np.linalg.det(basis) < 0:
        basis[:, np.argmin(abs(skew))] *= -1
    return basis


def _matches(src, dst, a, b, r):
    d, j = b.query(src @ r)
    e, i = a.query(dst @ r.T)
    return float((d.mean() + e.mean()) / 2), d, j, e, i


def _normals(points, tree):
    idx = tree.query(points, k=min(14, len(points)))[1]
    patch = points[idx]
    patch -= patch.mean(axis=1, keepdims=True)
    return np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)[1][:, :, 0]


def _step(src, dst, u, v, r, match):
    """Small-angle point-to-plane ICP with a weak point-to-point term."""
    _, d, j, e, i = match
    moved = src @ r
    residual = np.vstack((dst[j] - moved, dst - moved[i]))
    # For reverse correspondences differentiate the inverse rotation.
    anchor = np.vstack((moved, dst))
    normal = np.vstack((v[j], u[i] @ r))

    # Cauchy weights with separate noise scales and equal directional mass.
    def weights(dist):
        scale = max(2 * np.median(dist), np.finfo(float).eps)
        w = 1 / (1 + (dist / scale) ** 2)
        return w / max(w.sum(), np.finfo(float).eps)

    w = np.r_[weights(d), weights(e)]
    design = np.cross(anchor, normal)
    curvature = design.T @ (design * w[:, None])
    rhs = design.T @ (w * np.einsum("ij,ij->i", normal, residual))
    # A weak isotropic term retains constraints along flat surfaces.
    moment = anchor.T @ (anchor * w[:, None])
    curvature += 0.06 * (np.trace(moment) * np.eye(3) - moment)
    rhs += 0.06 * (w @ np.cross(anchor, residual))
    ridge = max(np.trace(curvature) * 1e-9, np.finfo(float).tiny)
    delta = np.linalg.solve(curvature + ridge * np.eye(3), rhs)
    angle = np.linalg.norm(delta)
    return delta * min(1.0, 0.30 / max(angle, 1e-15))


def align(source, target):
    """Return rotations and a JSON trace. Each cloud must span a nonzero extent."""
    src, dst = [np.asarray(x, dtype=float) for x in (source, target)]
    for cloud in (src, dst):
        if (
            cloud.ndim != 2
            or cloud.shape[1] != 3
            or len(cloud) < 3
            or not np.isfinite(cloud).all()
        ):
            raise ValueError("expected at least three finite XYZ rows")
        if not np.ptp(cloud, axis=0).any():
            raise ValueError("cannot register a single location")
    a, b = cKDTree(src), cKDTree(dst)
    candidates = _axes(src) @ _ORDERS @ _axes(dst).T
    initial = [_matches(src, dst, a, b, r) for r in candidates]
    order = sorted(range(len(initial)), key=lambda i: initial[i][0])
    top, runner = order[:2]
    coarse = initial[top][0]
    gap = initial[runner][0] - coarse
    best = candidates[top]
    loss = coarse
    winner = top
    runs = []
    u, v = _normals(src, a), _normals(dst, b)
    for start in order[:3]:
        r = candidates[start]
        match = initial[start]
        path = [match[0]]
        for _ in range(6):
            step = _step(src, dst, u, v, r, match)
            if np.linalg.norm(step) < 1e-5:
                break
            r = r @ Rotation.from_rotvec(step).as_matrix().T
            match = _matches(src, dst, a, b, r)
            path.append(match[0])
            if match[0] < loss:
                loss, best, winner = match[0], r, start
            if len(path) >= 3 and min(path[-2:]) >= min(path[:-2]):
                break
        runs.append({"candidate": start, "errors": path})
    trace = {
        "axes_error": initial[0][0],
        "coarse_error": coarse,
        "refine_error": loss,
        "gap": gap,
        "relative_gap": gap / max(initial[runner][0], 1e-15),
        "coarse_id": top,
        "refine_start": winner,
        "runs": runs,
    }
    return {"axes": candidates[0], "coarse": candidates[top], "refine": best}, trace
