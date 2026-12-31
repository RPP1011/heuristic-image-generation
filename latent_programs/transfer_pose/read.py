"""Read a fixed, already calibrated part tree from multiview depth observations."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from joints.infer import unpack
from tree.fit import DEV, HELD, cloud
from tree.probe import select
from tree.program import levels

ROOT = Path("cache/transfer_pose")
OLD = Path("cache/passive")


def quantize(q):
    return np.rint(np.clip(q, 0.0, 1.0) * 255).astype(np.uint8)


def axis(code):
    r, t = unpack(code)
    b = np.eye(3) - r
    center = np.linalg.pinv(b, rcond=1e-6) @ t
    return Rotation.from_matrix(r).as_rotvec(), center, t - b @ center


class Decoder:
    """Compose the learned screws. The pose derivative follows all parent rotations."""

    def __init__(self, m, mode="tree", limit=768):
        self.mode = mode
        masks = m["masks"]
        idx = np.flatnonzero(masks.any(0)) if limit else np.arange(masks.shape[1])
        if limit:
            idx = idx[:limit]
        self.x = m["points"][idx, :3].astype(float)
        self.mask = masks[:, idx]
        self.order = np.argsort(-levels(m["parent"]), kind="stable")
        self.axes = list(map(axis, m["codes"]))

    def forward(self, q, derivative=False):
        x = self.x.copy()
        if derivative:
            jac = np.zeros((len(x), len(q), 3))
        for i in self.order:
            mask = self.mask[i]
            omega, c, shift = self.axes[i]
            r = Rotation.from_rotvec(omega * q[i]).as_matrix()
            u = self.x[mask] if self.mode == "add" else x[mask]
            pos = (u - c) @ r.T
            if derivative:
                if self.mode != "add":
                    jac[mask] = jac[mask] @ r.T
                jac[mask, i] = np.cross(omega, pos) + shift
            x[mask] += pos + c + q[i] * shift - u
        return (x, jac) if derivative else x


def optimize(dec, target, start):
    q = start.copy()
    for j in range(15):
        x, J = dec.forward(q, True)
        d, idx = target.query(x)
        w = 1 / (1 + (d / max(0.013, 0.055 * 0.80**j)) ** 2)
        design = J.transpose(0, 2, 1).reshape(-1, len(q))
        a = design.T * np.repeat(w, 3)
        dq = np.linalg.solve(
            a @ design + 0.001 * np.eye(len(q)), a @ (target.data[idx] - x).ravel()
        )
        q = np.clip(q + np.clip(1.6 * dq, -0.18, 0.18), 0, 1)
        if np.max(np.abs(dq)) < 0.0004:
            break
    q = quantize(q)
    err = target.query(dec.forward(q / 255.0))[0]
    return q, float(np.minimum(err, 0.035).mean())


def infer(dec, targets):
    size = len(dec.axes)
    grid = np.array(list(product([0.125, 0.5, 0.875], repeat=size)))
    bank = np.stack([dec.forward(g)[::4] for g in grid])
    track = []
    coarse = []
    trace = []
    for target in targets:
        d = target.query(bank, distance_upper_bound=0.10)[0]
        cost = np.minimum(d, 0.10).mean(1)
        idx = cost.argsort()[:2]
        coarse.append(quantize(grid[idx[0]]))
        proposals = [*grid[idx]]
        if track:
            last = track[-1] / 255.0
            proposals.append(
                last if len(track) == 1 else np.clip(2 * last - track[-2] / 255.0, 0, 1)
            )
        options = [optimize(dec, target, q) for q in proposals]
        win = int(np.argmin([v for _, v in options]))
        track.append(options[win][0])
        trace.append(
            {
                "seeds": np.asarray(proposals).round(5).tolist(),
                "candidates": [code.tolist() for code, _ in options],
                "cost_mm": [round(1000 * err, 4) for _, err in options],
                "choice": win,
            }
        )
    return {
        "codes": np.stack(track).tolist(),
        "coarse": np.stack(coarse).tolist(),
        "trace": trace,
    }


def read(name, root):
    # Only the frozen tree and the observed 11-frame sensor file are read.
    model, _ = select(name)
    with np.load(root / f"{name}_sensor.npz") as data:
        poses, depth, f = data["poses"], data["depth"], float(data["focal"])
    targets = [cKDTree(cloud(d, poses, f)[0]) for d in depth[:11]]
    out = {key: infer(Decoder(model, key), targets) for key in ("tree", "add")}
    print(name, out["tree"]["codes"][-1], flush=True)
    return out


if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    names = DEV + HELD if "--all" in sys.argv else DEV
    root = ROOT if fresh else OLD
    tag = "fresh" if fresh else "original"
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(read, names, [root] * len(names)))
    path = (
        Path(f"run/pose_{tag}.json")
        if "--all" in sys.argv
        else ROOT / f"dev_{tag}.json"
    )
    path.write_text(json.dumps(dict(zip(names, rows, strict=True)), indent=2) + "\n")
