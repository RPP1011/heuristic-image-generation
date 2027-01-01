"""Select simple pairwise tests on the manually marked people and mined lookalikes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .generalize_study import image
from .profile_shape import HERE, candidates, tables
from .relative_shape import grid


def examples():
    marks = json.loads((HERE / "shoulder_marks.json").read_bytes())
    rng = np.random.default_rng(154)
    a, b = tables()
    features = []
    labels = []

    def add(patch, y):
        features.extend([patch.ravel(), patch[:, :, ::-1].ravel()])
        labels.extend([y, y])

    for uid, points in marks.items():
        gray = cv2.cvtColor(image(int(uid), False), cv2.COLOR_RGB2GRAY)
        for x, y, d in points:
            add(grid(gray, x, y, d), 1)
            for _ in range(3):
                i, j, k = rng.uniform(-0.12, 0.12, 3)
                add(grid(gray, x + i * d, y + j * d, d * (1 + k)), 1)
        hits = candidates(gray, b + 0.35 * a, minimum=0.4, limit=5)
        for _, x, y, d, *_ in hits:
            if not points:
                add(grid(gray, x, y, d), -1)
            elif any(
                np.hypot(x - u, y - v) < 0.32 * w and 0.68 < d / w < 1.44
                for u, v, w in points
            ):
                add(grid(gray, x, y, d), 1)
    return np.stack(features), np.asarray(labels, "f")


def learn(samples, labels, steps=160):
    # Draw comparisons within a channel. A decision stump tests one difference.
    rng = np.random.default_rng(12)
    count = 11500
    channel = rng.integers(0, 6, count)
    a, b = rng.integers(0, 225, (2, count)) + 225 * channel
    threshold = rng.choice([-0.8, -0.35, 0, 0.35, 0.8], count)
    units = 4096
    threshold = np.rint(threshold * units).astype(int)
    x = np.empty((count, len(labels)), "f")
    for k in range(0, count, 256):
        sl = slice(k, k + 256)
        tests = samples[:, a[sl]] - samples[:, b[sl]] > threshold[sl] / units
        x[sl] = np.where(tests.T, labels, -labels)
    # Discrete AdaBoost using the weighted error of each rule and a closed form vote.
    weights = np.where(
        labels == 1, 0.5 / (labels == 1).sum(), 0.5 / (labels == -1).sum()
    ).astype("f")
    chosen = []
    for _ in range(steps):
        edge = x @ weights
        j = np.argmax(abs(edge))
        vote = np.arctanh(np.clip(edge[j], -0.95, 0.95))
        vote = round(float(vote) * units)
        chosen.append([int(a[j]), int(b[j]), int(threshold[j]), vote])
        weights *= np.exp(-x[j] * (vote / units))
        weights /= weights.sum()
    return {"units": units, "tests": chosen}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(learn(*examples()), separators=(",", ":")) + "\n")
