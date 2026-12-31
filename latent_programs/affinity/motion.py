"""Learn grouping from consistency across time. No motion or instance labels."""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .data import OUT
from .features import NAMES, describe, norm, pair_features

GRID = np.mgrid[3:126:4, 3:126:4][::-1].reshape(2, -1).T.copy().astype("f")
BINS = [4, 12, 24, 40, 65]


def displacements(im, target):
    a, b = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in [im, target]]
    params = {"winSize": (13, 13), "maxLevel": 2, "minEigThreshold": 0.0002}
    xy, ok, err = cv2.calcOpticalFlowPyrLK(a, b, GRID, None, **params)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, xy, None, **params)
    valid = (
        (ok[:, 0] > 0)
        & (ok2[:, 0] > 0)
        & (err[:, 0] < 25)
        & (norm(GRID - back) < 1.3)
        & ((xy >= 1) & (xy <= 126)).all(1)
    )
    if valid.sum() < 20:
        return None
    pts = GRID[valid]
    end = xy[valid]
    camera, _ = cv2.estimateAffinePartial2D(
        pts, end, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if camera is None:
        return None
    move = end - pts @ camera[:, :2].T - camera[:, 2]
    return pts.astype("i4"), move


def pairs(frames, rng):
    for old, new in itertools.pairwise(frames):
        tracks = displacements(old, new)
        if tracks is None:
            continue
        xy, motion = tracks
        speed = norm(motion)
        active = np.flatnonzero(speed >= 1.6)
        if len(active) < 4:
            continue
        s = rng.choice(active, size=18000)
        t = rng.integers(len(xy), size=len(s))
        distance = norm(xy[s] - xy[t])
        mismatch = norm(motion[s] - motion[t])
        near = mismatch < 0.5 + 0.23 * speed[s]
        far = mismatch > 1.1 + 0.66 * speed[s]
        field = describe(old)
        for j, (lo, hi) in enumerate(itertools.pairwise(BINS)):
            ok = (distance >= lo) & (distance < hi)
            plus = np.flatnonzero(ok & near)
            minus = np.flatnonzero(ok & far)
            n = min(384, len(plus), len(minus))
            if n < 5:
                continue
            take = np.r_[
                rng.choice(plus, n, replace=False), rng.choice(minus, n, replace=False)
            ]
            values = pair_features(field, xy[s[take]], xy[t[take]])
            yield j, values.reshape(2, n, -1)


def clip(item):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(181)
    name, paths = item
    rng = np.random.default_rng(int(name, 16))
    frames = [np.load(p) for p in paths]
    assert all(im.shape == (128, 128, 3) for im in frames)
    bins = [[] for _ in BINS[:-1]]
    for j, batch in pairs(frames, rng):
        bins[j].append(batch)
    return name, [np.concatenate(items, axis=1) if items else None for items in bins]


def collect(phase):
    split = json.loads((OUT / "split.json").read_text())["clips"][phase]
    with ProcessPoolExecutor(max_workers=3) as pool:
        yield from pool.map(clip, sorted(split.items()))


def main():
    counts = {}
    means, second = [], []
    for name, groups in collect("fit"):
        counts[name] = [0 if v is None else v.shape[1] for v in groups]
        available = [v.astype(float) for v in groups if v is not None]
        if available:
            means.append(np.mean([v.mean(1) for v in available], axis=0))
            second.append(
                np.mean(
                    [v.transpose(0, 2, 1) @ v / v.shape[1] for v in available],
                    axis=(0, 1),
                )
            )
    moments = {
        "columns": NAMES,
        "n": len(means),
        "means": np.mean(means, axis=0).round(7).tolist(),
        "moment": np.mean(second, axis=0).round(7).tolist(),
    }
    (OUT / "moments.json").write_text(json.dumps(moments, separators=(",", ":")) + "\n")
    (OUT / "fit-counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(len(means), np.sum(list(counts.values()), axis=0))


if __name__ == "__main__":
    main()
