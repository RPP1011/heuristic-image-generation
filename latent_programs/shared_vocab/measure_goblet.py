"""Fit paired edge statistics and small threshold trees from RGB survey marks.

The original survey scanned bottles, stemmed glasses and cups together.
Keep all three sampling widths and jitter draws for reproducibility.
Only the middle profile supplies decisions to the deployed detector.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from .generalize_study import image
from .goblet_shape import (
    ASPECT,
    HEIGHT,
    PAD,
    UNIT,
    WIDTH,
    categorical,
    describe,
    fields,
    find,
    levels,
)
from .label_targets import inventory
from .measure_near import rules
from .profile_shape import HERE

KINDS = ("b", "g", "c")
WIDTHS = (7, WIDTH, 13)
ASPECTS = (0.268, ASPECT, 0.855)


def offsets(k):
    return (WIDTHS[k] - 1) / 2 - 4 + 0.25, (HEIGHT - 1) / 2 - PAD - 1 + 0.25


def samples(task):
    g, items, seed = task
    rng = np.random.default_rng(seed)
    pos = [[] for _ in WIDTHS]
    neg = [[] for _ in WIDTHS]
    for d, q in levels(g):
        if len(q) < HEIGHT:
            continue
        if not items:
            for k, w in enumerate(WIDTHS):
                if q.shape[1] < w:
                    continue
                j = rng.integers(0, len(q) - HEIGHT + 1)
                u = rng.integers(0, q.shape[1] - w + 1)
                neg[k].append(q[j : j + HEIGHT, u : u + w].copy())
            continue
        for tag, left_edge, t, r, b in items:
            k = KINDS.index(tag)
            w = WIDTHS[k]
            h = b - t
            if (
                h < 11
                or r - left_edge < 3
                or abs(np.log(h / d)) > 0.156
                or abs(np.log((r - left_edge) / (h * ASPECTS[k]))) > 0.60
            ):
                continue
            ox, oy = offsets(k)
            x = (left_edge + r) * 0.5 * UNIT / d - ox
            y = (t + b) * 0.5 * UNIT / d - oy
            for j in range(round(y) - 1, round(y) + 2):
                for u in range(round(x) - 1, round(x) + 2):
                    if (
                        abs(y - j) > 0.84
                        or abs(x - u) > (0.61 if k == 0 else 0.79)
                        or j < 0
                        or u < 0
                        or j + HEIGHT > len(q)
                        or u + w > q.shape[1]
                    ):
                        continue
                    pos[k].append(q[j : j + HEIGHT, u : u + w].copy())
    return pos, neg


def mirror(X):
    t = X[:, :, ::-1, :][:, :, :, [0, 1, 3, 2, 4, 5]].copy()
    t[:, :, :, 4] *= -1
    return t


def fit_v(P, N):
    def extract(pool):
        a = np.stack(pool)
        a = np.vstack((a, mirror(a)))
        return categorical(a.reshape(-1, a.shape[2], 6)).reshape(*a.shape[:3])

    def pair(A):
        u = A.shape[-1] // 2
        return A[:, :, :u].astype(int) * 10 + A[:, :, ::-1][:, :, :u]

    def hist(a):
        a = a.reshape(len(a), -1)
        bins = (100 * np.arange(a.shape[1]))[None, :]
        return np.bincount((a + bins).ravel(), minlength=bins.size * 100).reshape(
            -1, 10, 10
        ).astype(float) / len(a)

    ph = hist(pair(extract(P)))
    nh = hist(pair(extract(N)))

    def smooth(h):
        return (
            h.mean(0) * 0.10
            + h.sum(1, keepdims=True) * h.sum(2, keepdims=True) * 0.45
            + 0.45 * h
        )

    p = smooth(ph)
    n = smooth(nh)
    votes = np.log((p + 0.002) / (n + 0.002))
    # reduce influence of a single feature repeated vertically
    votes -= np.mean(votes, axis=0, keepdims=True) * 0.67
    return np.clip(votes, -1.1, 1.1).reshape(HEIGHT, -1, 100)


def probes(items, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for tag, left_edge, t, r, b in items:
        h = b - t
        cx = (left_edge + r) * 0.5
        cy = (b + t) * 0.5
        k = KINDS.index(tag)
        if (
            h < 11
            or r - left_edge < 3
            or abs(np.log((r - left_edge) / (h * ASPECTS[k]))) > 0.64
        ):
            continue
        for _ in range(12):
            f = 1 + rng.uniform(-0.11, 0.11)
            rows.append(
                [
                    k,
                    cx + (r - left_edge) * rng.uniform(-0.12, 0.12),
                    cy + h * rng.uniform(-0.075, 0.075),
                    h * f,
                ]
            )
    return np.array(rows, "f").reshape(-1, 4)


def overlaps(rows, marks, k):
    if not len(marks):
        return np.zeros(len(rows))
    _, x, y, h = rows[:, :4].T
    left, top, right, bottom = np.array(marks).T[:, :, None]
    w = h * ASPECTS[k]
    inter = np.maximum(
        0, np.minimum(x + w * 0.5, right) - np.maximum(x - w * 0.5, left)
    ) * np.maximum(0, np.minimum(y + h * 0.5, bottom) - np.maximum(y - h * 0.5, top))
    return (inter / ((right - left) * (bottom - top) + w * h - inter)).max(0)


def paired(frames, marks):
    """Estimate cell-pair frequencies and compare them to random background."""
    ids = sorted(frames)
    np.random.default_rng(392).shuffle(ids)
    pos = []
    neg = []
    for j, i in enumerate(ids):
        if i not in marks and j >= 72:
            continue
        P, N = samples((frames[i], marks.get(i, []), j))
        pos.extend(P[1])
        neg.extend(N[1])
    return np.rint(fit_v(pos, neg) * 100).astype(int).tolist()


def comparisons(g, items, rows, seed):
    """Additional positive shifts and hard negative peaks from all fitting images."""
    pos = probes(items, seed)
    pos = pos[pos[:, 0] == 1, 1:4]
    x = describe(g, np.vstack((rows[:, :3], pos)))
    marks = [s[1:] for s in items if s[0] == "g"]
    overlap = overlaps(np.column_stack((np.ones(len(rows), dtype="f"), rows)), marks, 1)
    examples = []
    for j, a in enumerate(overlap):
        if a >= 0.47:
            examples.append((x[j], 1, 5.0))
        elif a < 0.175 and j < 8:
            examples.append((x[j], 0, 1.0))
    examples.extend((row, 1, 1.0) for row in x[len(rows) :])
    return examples


def inspect(task):
    g, items, pairs, seed = task
    rows = find(fields(g), pairs)
    return comparisons(g, items, rows, seed)


def read(task):
    return cv.cvtColor(image(*task), cv.COLOR_RGB2GRAY)


def fit(pool):
    data = json.loads((HERE / "goblet_marks.json").read_bytes())
    marks = {int(i): v for i, v in data["boxes"].items()}
    ids = data["pool"]
    groups, small = inventory()
    large = set(groups["additional"] + groups["extension"] + groups["confirmation"])
    if set(marks) - set(ids) or set(ids) & set(small) or len(set(ids)) != len(ids):
        raise ValueError("Invalid survey inventory")
    frames = dict(
        zip(
            ids,
            pool.imap(read, ((i, i in large) for i in ids), chunksize=10),
            strict=True,
        )
    )
    votes = paired(frames, marks)
    lookup = np.pad(np.array(votes, "f") / 100, ((0, 0), (0, 0), (0, 156)))
    tasks = ((frames[i], marks.get(i, []), lookup, j) for j, i in enumerate(ids))
    trees = rules([r for rows in pool.imap(inspect, tasks, chunksize=6) for r in rows])
    return {"pairs": votes, **trees}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cv.setNumThreads(1)
    with Pool(args.workers) as pool:
        result = fit(pool)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
