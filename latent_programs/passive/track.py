"""Fixed multi-camera flow preprocessing. No part IDs, actuator or future data."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from tree.fit import cloud

ROOT = Path("cache/passive")
COUNT = 2048


def surface(y, x, z, p, f):
    d = z / 1000
    return (
        np.stack([(x - 96) * d / f, (95 - y) * d / f, -d], axis=-1) @ p[:3, :3].T
        + p[:3, 3]
    )


def pairs(prev, after, d1, d2, pose, focal):
    # Subpixel flow indicates where to look for a depth observation.
    motion = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    motion.setFinestScale(0)
    motion.setPatchSize(6)
    motion.setPatchStride(2)
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (prev, after)]
    flow = motion.calc(*gray, None)
    back = motion.calc(gray[1], gray[0], None)
    y, x = np.nonzero(d1)
    dx, dy = flow[y, x].T
    v = np.rint(y + dy).astype(int).clip(0, 191)
    u = np.rint(x + dx).astype(int).clip(0, 191)
    p = surface(y, x, d1[y, x], pose, focal)
    q = surface(y + dy, x + dx, d2[v, u], pose, focal)
    cycle = np.linalg.norm(flow[y, x] + back[v, u], axis=1)
    good = (cycle < 1.9) & (np.linalg.norm(p - q, axis=1) < 0.19)
    # At a static surface with identical depth and radiance, silence background bleed.
    same = (d1[y, x] == d2[y, x]) & (prev[y, x] == after[y, x]).all(1)
    q[same] = p[same]
    return p[good | same], (q - p)[good | same]


def propagate(x, p, d):
    dist, idx = cKDTree(p).query(x, k=min(32, len(p)))
    delta = d[idx]
    median = np.median(delta, axis=1)
    residual = np.linalg.norm(delta - median[:, None], axis=2)
    w = 1 / (1 + (dist / 0.023) ** 2) / (1 + (residual / 0.009) ** 2)
    return x + (w[:, :, None] * delta).sum(1) / w.sum(1)[:, None]


def input_cloud(name, root=ROOT):
    with np.load(root / f"{name}_sensor.npz") as data:
        return cloud(data["depth"][-1], data["poses"], float(data["focal"]))


def track(name, root=ROOT):
    cv2.setNumThreads(1)
    with np.load(root / f"{name}_sensor.npz") as data:
        depth, poses, f = data["depth"], data["poses"], float(data["focal"])
    with np.load(root / f"{name}_rgb.npz") as frames:
        rgb = frames["rgb"]
    x = input_cloud(name, root)[0][:COUNT]
    tracks = [x]
    for i in range(10, 0, -1):
        rows = [
            pairs(rgb[i, j], rgb[i - 1, j], depth[i, j], depth[i - 1, j], pose, f)
            for j, pose in enumerate(poses)
        ]
        p, d = map(np.concatenate, zip(*rows))
        x = propagate(x, p, d)
        tracks.append(x)
    mm = np.rint(np.stack(tracks) * 1000).astype("<i2")
    np.savez_compressed(
        root / f"{name}_tracks.npz", mm=mm[0], delta=np.diff(mm, axis=0)
    )
    print(name, mm.shape, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(track, sys.argv[1:] or ["kuka", "a1"]))
