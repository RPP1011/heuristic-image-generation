"""Positive and distractor matches from forward/backward tracking on RGB training clips."""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from seams.tracks import sites

from .data import ROOT
from .features import NAMES, blocks


def clip(item):
    key, paths = item
    cv2.setNumThreads(1)
    rng = np.random.default_rng(int(key, 16) + 28343)
    frames = [np.load(p) for p in paths]
    rows = []
    for old, new in itertools.pairwise(frames):
        u, v, _ = sites(
            cv2.cvtColor(old, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(new, cv2.COLOR_RGB2GRAY),
            rng,
        )
        if not len(u):
            continue
        # Vary offsets to cover both fine and coarse confusions.
        angle = rng.uniform(0, 2 * np.pi, len(v))
        delta = np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(
            8, 48, (len(v), 1)
        )
        bad = np.where((v + delta < 0) | (v + delta > 127), v - delta, v + delta)
        # Independent monotone or contrast-inverted channels discourage copying absolute color.
        light = rng.uniform(0.55, 1.6, 3)
        scaled = np.clip(255 * (new / 255) ** light, 0, 255).astype("uint8")
        if rng.random() < 0.28:
            scaled = 255 - scaled
        target = np.vstack([v, bad])
        values = []
        for a, b in zip(blocks(old, u), blocks(scaled, target), strict=True):
            good, wrong = np.split(b, 2)
            values.append(np.sum(a * (good - wrong), axis=1))
        rows.append(np.stack(values, 1))
    if not rows:
        return key, 0, None
    x = np.concatenate(rows).astype(float)
    return key, len(x), (x.mean(0), x.T @ x / len(x))


def run():
    split = json.loads(Path("run/affinity/split.json").read_bytes())["clips"]["fit"]
    counts = {}
    values = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for key, n, x in pool.map(clip, sorted(split.items())):
            counts[key] = n
            if n:
                values.append(x)
    first, second = zip(*values, strict=True)
    data = {
        "columns": NAMES,
        "count": len(values),
        "mean": np.mean(first, 0).round(8).tolist(),
        "second": np.mean(second, 0).round(8).tolist(),
    }
    ROOT.mkdir(exist_ok=True)
    (ROOT / "moments.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    (ROOT / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(len(values), sum(counts.values()))


if __name__ == "__main__":
    run()
