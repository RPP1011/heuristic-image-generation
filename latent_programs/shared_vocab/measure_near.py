"""Measure local tests from independently outlined small people in RGB frames."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from .generalize_study import image, splits
from .measure_anchors import fit
from .near_shape import HEIGHT, LEVELS, STEPS, WIDTH, describe, grid, scans
from .profile_shape import HERE


def read(i):
    return cv.cvtColor(image(i, False), cv.COLOR_RGB2GRAY)


def boxes(items):
    return [
        (0.5 * (l + r), y, b - y)
        for l, y, r, b in items
        if 8 <= b - y <= 78 and 0.105 < (r - l) / (b - y) < 0.67
    ]


def gather(task):
    g, items = task
    patches = []
    for x, t, h in boxes(items):
        for size in LEVELS:
            if abs(np.log(size / h)) > 0.146:
                continue
            a = grid(g, size)
            xx = x * STEPS / size - 0.25
            yy = (t + h * 0.5) * STEPS / size + 0.25 - STEPS * 0.5
            for u in range(round(xx) - 1, round(xx) + 2):
                for v in range(round(yy) - 1, round(yy) + 2):
                    if (
                        not 0 <= v <= len(a) - HEIGHT
                        or not 0 <= u <= a.shape[1] - WIDTH
                    ):
                        continue
                    if ((u - xx) / 0.73) ** 2 + ((v - yy) / 1.13) ** 2 <= 1:
                        patches.append(a[v : v + HEIGHT, u : u + WIDTH].copy())
    return patches


def background(task):
    g, seed = task
    rng = np.random.default_rng(seed)
    patches = []
    for h in rng.choice(LEVELS, 2, replace=False):
        a = grid(g, h)
        if len(a) < HEIGHT:
            continue
        for _ in range(8):
            v = rng.integers(len(a) - HEIGHT + 1)
            u = rng.integers(a.shape[1] - WIDTH + 1)
            patches.append(a[v : v + HEIGHT, u : u + WIDTH].copy())
    return patches


def mine(task):
    g, items, model = task
    out = []
    for s, x, t, d, q in scans(g, model, limit=6, patches=True):
        if all(
            abs(x - 0.5 * (l + r)) > max(0.24 * d, 0.63 * (r - l))
            or abs(t + 0.5 * d - 0.5 * (y + b)) > 0.48 * max(b - y, d)
            for l, y, r, b in items
        ):
            out.append(q)
            if len(out) == 2:
                break
    return out


def train(marks, frames, pool):
    order = sorted(frames)
    np.random.default_rng(5812).shuffle(order)
    positives = [
        q
        for rows in pool.imap(
            gather, [(frames[i], marks[i]) for i in order if i in marks], chunksize=4
        )
        for q in rows
    ]
    negatives = [
        q
        for rows in pool.imap(
            background, [(frames[i], j) for j, i in enumerate(order[:192])], chunksize=6
        )
        for q in rows
    ]
    weights = None
    for lo, hi in [(0, 460), (460, 1450), (0, 0)]:
        print("fit", len(positives), len(negatives), flush=True)
        weights = fit(positives, negatives, weights)
        template = weights[:-1].reshape(HEIGHT, WIDTH, 8).astype("f")
        print("bias", weights[-1], "norm", float(np.linalg.norm(template)), flush=True)
        tasks = [(frames[i], marks.get(i, []), template) for i in order[lo:hi]]
        for rows in pool.imap(mine, tasks, chunksize=8):
            negatives.extend(rows)
    return {
        "template": np.rint(template * 1e5).astype(int).tolist(),
        "bias": float(weights[-1]),
    }


def combined(marks):
    for i, x, y, h, sign in json.loads((HERE / "march_marks.json").read_bytes()):
        if sign == 1 and h <= 75:
            items = marks.setdefault(i, [])
            if all(
                abs(x - (l + r) / 2) > 0.20 * h or abs(y - b) > 0.23 * h
                for l, t, r, b in items
            ):
                items.append(
                    [x + 0.5 - 0.16 * h, y + 0.5 - h, x + 0.5 + 0.16 * h, y + 0.5]
                )
    return marks


def overlaps(items, rr):
    if not items or not rr:
        return np.zeros((len(items), len(rr)))
    l, t, r, b = np.asarray(items).T[:, :, None]
    _, x, y, h = np.asarray(rr).T
    w = h * 0.36
    area = np.maximum(
        0, np.minimum(x + w / 2, r) - np.maximum(x - w / 2, l)
    ) * np.maximum(0, np.minimum(y + h, b) - np.maximum(y, t))
    return area / np.maximum((r - l) * (b - t) + h * w - area, 1)


def scan_training(task):
    g, weights = task
    candidates = {}
    for w in weights:
        for row in scans(g, w, limit=15):
            candidates[row[1:4]] = row[:4]
    data = list(candidates.values())
    return data, describe(g, [r[1:] for r in data])


def measurements(i, g, rr, features, boxes, review):
    """Prefer explicit judgments and ignore ambiguous offsets around manual marks."""
    votes = {(x, t, h): v for x, t, h, v in review.get(i, [])}
    other = []
    for z, row, features_row in zip(
        overlaps(boxes, rr).max(0, initial=0), rr, features, strict=True
    ):
        anchor = tuple(row[1:])
        if anchor in votes:
            continue
        if z > 0.46:
            yield features_row, 1, 7.0
        elif z < 0.18:
            yield features_row, -1, 1.0
    for anchor, v in votes.items():
        if v:
            other.append(anchor)
    if other:
        for q, fx in zip(other, describe(g, other), strict=True):
            sign = votes[q]
            yield fx, sign, 7.0 if sign > 0 else 2.0


def rules(rows):
    """Learn small decision trees and export just the measurement checks and leaf votes."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    features, labels, weights = zip(*rows, strict=True)
    print("measured", len(labels), "positive", labels.count(1), flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=120,
        max_leaf_nodes=6,
        min_samples_leaf=12,
        l2_regularization=4,
        max_bins=64,
        early_stopping=False,
        random_state=318,
    )
    model.fit(np.stack(features), labels, sample_weight=np.asarray(weights))
    forest = []
    for (estimator,) in model._predictors:
        tree = []
        for node in estimator.nodes:
            if node["is_leaf"]:
                tree.append(round(float(node["value"]), 7))
            else:
                tree.append(
                    [
                        int(node["feature_idx"]),
                        float(node["num_threshold"]),
                        int(node["left"]),
                        int(node["right"]),
                    ]
                )
        forest.append(tree)
    return {"intercept": float(model._baseline_prediction.item()), "checks": forest}


def add_checks(model, marks, frames, examples):
    review = {
        int(k): v
        for k, v in json.loads((HERE / "near_review.json").read_bytes()).items()
    }
    if not review.keys() <= frames.keys():
        raise ValueError("Review outside fitting pool")
    data = (
        row
        for i, (rr, xx) in zip(sorted(frames), examples, strict=True)
        for row in measurements(i, frames[i], rr, xx, marks.get(i, []), review)
    )
    return {**model, **rules(data)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--marks", type=Path, default=HERE / "near_marks.json")
    args = cli.parse_args()
    cv.setNumThreads(1)
    groups, small = splits()
    allowed = set(groups["development"] + groups["reserved"]) - set(small)
    marks = combined(
        {int(i): v for i, v in json.loads(args.marks.read_bytes()).items()}
    )
    if not marks.keys() <= allowed:
        raise ValueError("Mark outside fitting pool")
    with Pool(args.workers) as pool:
        frames = dict(
            zip(
                sorted(allowed),
                pool.imap(read, sorted(allowed), chunksize=10),
                strict=True,
            )
        )
        narrow = train(combined({}), frames, pool)
        model = train(marks, frames, pool)
        model["narrow"] = narrow["template"]
        w = [np.asarray(model[k], "f") / 1e5 for k in ["narrow", "template"]]
        tasks = [(frames[i], w) for i in sorted(frames)]
        model = add_checks(
            model, marks, frames, pool.imap(scan_training, tasks, chunksize=8)
        )
    args.output.write_text(json.dumps(model, separators=(",", ":")) + "\n")
