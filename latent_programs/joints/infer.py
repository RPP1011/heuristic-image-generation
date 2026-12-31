"""Two-state rigid component inference. Infer one transform from depth evidence."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .observe import capture, visibility


def nn(ref, p):
    return cKDTree(ref).query(p)[0]


def seeds(pts, other, maps):
    empty, same, _ = visibility(pts, maps).T
    return (empty > 0) & (same == 0) & (nn(other, pts) > 0.014)


def axes(x):
    _, v = np.linalg.eigh(np.cov(x.T))
    v[:, -1] *= np.linalg.det(v)
    return v


def solve(a, b):
    # Symmetric, truncated point-to-point registration. PCA signs are ambiguous.
    rng = np.random.default_rng(31)
    a = a[rng.permutation(len(a))[:1800]]
    b = b[rng.permutation(len(b))[:1800]]
    I = np.eye(3)
    if min(len(a), len(b)) < 12:
        return [(0.0, I, np.zeros(3), "still")]
    A, B = axes(a), axes(b)
    start = [(I, "slide"), (I, "rigid")]
    for s in ([1, 1, 1], [1, -1, -1], [-1, -1, 1], [-1, 1, -1]):
        start.append((B @ np.diag(s) @ A.T, "rigid"))
    # Additional minimal rotations that align principal directions without
    # introducing a twist around them.
    for u, v in zip(A.T, B.T, strict=True):
        v = v if v @ u > 0 else -v
        w = np.cross(u, v)
        start.append(
            (
                Rotation.from_rotvec(
                    w * np.arccos((u @ v).clip(-1, 1)) / max(np.linalg.norm(w), 1e-9)
                ).as_matrix(),
                "rigid",
            )
        )
    ta, tb = cKDTree(a), cKDTree(b)
    solutions = []
    for r, kind in start:
        t = b.mean(0) - r @ a.mean(0)
        for step in range(18):
            da, ia = tb.query(a @ r.T + t)
            db, ib = ta.query((b - t) @ r)
            x = np.concatenate([a, a[ib]])
            y = np.concatenate([b[ia], b])
            d = np.r_[da, db]
            w = 1 / (1 + (d / max(0.015, 0.11 * 0.85**step)) ** 2)
            w = w[:, None] / w.sum()
            xa, ya = (x * w).sum(0), (y * w).sum(0)
            if kind == "rigid":
                u, _, v = np.linalg.svd(((x - xa) * w).T @ (y - ya))
                r = (u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v).T
            t = ya - r @ xa
        d = np.r_[tb.query(a @ r.T + t)[0], ta.query((b - t) @ r)[0]]
        cost = np.minimum(d, 0.08).mean() + 0.004 * Rotation.from_matrix(r).magnitude()
        solutions.append((float(cost), r, t, kind))
    return solutions


def pack(r, t):
    # Signed tenth-degrees in axis-angle space and 1 mm translation codes.
    return np.rint(
        np.r_[Rotation.from_matrix(r).as_rotvec(degrees=True) * 10, t * 1000]
    ).astype(np.int16)


def unpack(code):
    return Rotation.from_rotvec(code[:3] / 10, degrees=True).as_matrix(), code[
        3:
    ] / 1000


def infer(name, n=12):
    first, a = capture(name, "start", n)
    second, b = capture(name, "end", n)
    x, y = first[:, :3], second[:, :3]
    ma = seeds(x, y, b)
    mb = seeds(y, x, a)
    candidates = solve(x[ma], y[mb])
    costs = np.array([v[0] for v in candidates])
    choice = 0 if costs[0] <= costs.min() + 0.0005 else costs.argmin()
    _, r, t, _ = candidates[choice]
    code = pack(r, t)
    r, t = unpack(code)
    # Recover points close to the hinge or hidden in some cameras. Compare
    # stationary and moving explanations, then smooth on the observed surface.
    stay = nn(y, x)
    move = nn(y, x @ r.T + t)
    neighbors = cKDTree(x).query(x, k=16)[1]
    initial = ma | ((move + 0.006 < stay) & (move < 0.022))
    active = initial[neighbors].mean(1) >= 0.5
    return {
        "code": code,
        "slide": pack(*candidates[0][1:3]),
        "candidates": np.stack([pack(*row[1:3]) for row in candidates]),
        "cost": costs,
        "choice": choice,
        "seed": np.packbits(ma),
        "active": np.packbits(active),
        "size": len(x),
        "digest": hashlib.sha256(
            np.rint(x * 10000).astype("<i4").tobytes()
        ).hexdigest(),
        "counts": np.array([ma.sum(), mb.sum(), active.sum()]),
        "views": n,
    }


def save(name, n):
    result = infer(name, n)
    Path("run").mkdir(exist_ok=True)
    np.savez_compressed(f"run/joint_{name}_{n}.npz", **result)
    print(
        name, n, result["counts"], result["code"], result["cost"].round(4), flush=True
    )
