"""Use only RGB-derived trajectories. Verify local search on separate videos."""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np

from affinity.motion import GRID
from discovery.hidden import interval

from .landmarks import COLUMNS, METHODS, ROOT, light, locate, similarity


def sites(a, b, rng):
    params = {"winSize": (13, 13), "maxLevel": 2, "minEigThreshold": 0.0002}
    old, new = [x.astype("uint8") for x in (a, b)]
    end, ok, e = cv2.calcOpticalFlowPyrLK(old, new, GRID, None, **params)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(new, old, end, None, **params)
    usable = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (e[:, 0] < 25)
    usable &= np.linalg.norm(back - GRID, axis=1) < 1.3
    usable &= ((end >= 11) & (end <= 116)).all(1)
    take = np.flatnonzero(usable)
    if len(take) > 256:
        take = rng.choice(take, 256, replace=False)
    start = GRID[take].astype(int)
    dest = end[take]
    angle = rng.uniform(-np.pi, np.pi, len(take))
    noise = np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(
        4, 10, (len(take), 1)
    )
    guess = np.rint(dest + noise).astype(int)
    return start, dest, guess


def clip(item, phase):
    key, paths = item
    cv2.setNumThreads(1)
    rng = np.random.default_rng(int(key, 16) + 9731)
    frames = [light(np.load(p)) for p in paths]
    rows = []
    for a, b in itertools.pairwise(frames):
        xy, v, q = sites(a, b, rng)
        if not len(xy):
            continue
        if phase == "fit":
            rows.append(similarity(a, b, xy, np.stack([np.rint(v).astype(int), q], 1)))
        else:
            hits = locate(a, b, xy, q, True)
            err = np.linalg.norm(hits - v, axis=2)
            rows.append(np.stack([err <= 3, err], 2).transpose(1, 0, 2))
    if not rows:
        return key, 0, None
    data = np.concatenate(rows, axis=0).astype(float)
    if phase == "fit":
        x = data.reshape(-1, len(COLUMNS))
        return key, len(data), (data.mean(0), x.T @ x / len(x))
    return key, len(data), data.mean(0).T


def collect(phase):
    from pathlib import Path

    split = json.loads(Path("run/affinity/split.json").read_text())["clips"][phase]
    with ProcessPoolExecutor(max_workers=3) as pool:
        yield from pool.map(partial(clip, phase=phase), sorted(split.items()))


def fit():
    counts = {}
    values = []
    for key, n, m in collect("fit"):
        counts[key] = n
        if n:
            values.append(m)
    means, moments = zip(*values, strict=True)
    doc = {
        "columns": COLUMNS,
        "n": len(values),
        "means": np.mean(means, 0).round(8).tolist(),
        "moment": np.mean(moments, 0).round(8).tolist(),
    }
    ROOT.mkdir(exist_ok=True)
    (ROOT / "moments.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    (ROOT / "fit-counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(len(values), sum(counts.values()))


def validate():
    records = {}
    values = []
    for key, n, rows in collect("test"):
        records[key] = {"sites": n, "mean": rows.tolist() if n else None}
        if n:
            values.append(rows)
    x = np.stack(values)
    doc = {
        "methods": METHODS,
        "metrics": ["hit", "distance"],
        "clips": records,
        "mean": interval(x),
        "delta": interval(x[:, :, -1:] - x),
    }
    (ROOT / "tracks.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(
        len(values),
        sum(r["sites"] for r in records.values()),
        doc["mean"],
        doc["delta"],
    )


if __name__ == "__main__":
    fit()
