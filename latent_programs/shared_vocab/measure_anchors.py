"""Measure edge votes on manually located examples and mine confusing peaks."""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from .anchor_shape import scan, windows
from .generalize_study import image, splits
from .profile_shape import HERE


def parts(marks):
    for role, view, l, t, r, b in marks:
        w, h = r - l, b - t
        d = max(w, h * 0.87)
        if d < 13 or min(w, h) < 6:
            continue
        name = role
        if role in ("car", "train", "bus", "truck"):
            name = ("car" if role == "car" else "coach") + (
                "_end" if h > 0.64 * w else "_side"
            )
        if role in ("tv", "lid"):
            name = "framed"
        if role in ("dog", "cat") and view != "front":
            name += "_side"
        yield name, (l + r) / 2 - 0.5, (t + b) / 2 - 0.5, d, h / d


def examples(task):
    g, marks = task
    for a, d, x, y in windows(g):
        for name, cx, cy, width, aspect in parts(marks):
            if abs(np.log(d / width)) > 0.154:
                continue
            yy, xx = np.where((x - cx) ** 2 + (y[:, None] - cy) ** 2 < (0.115 * d) ** 2)
            for j, i in zip(yy, xx, strict=True):
                yield name, a[j, i].copy(), aspect


def positive(task):
    return list(examples(task))


def random_patches(g):
    out = []
    for a, d, x, y in windows(g):
        # A mixture of central and off-center negatives at all scales.
        i, j = len(x) // 2, len(y) // 2
        out.extend(
            [a[j, i].copy(), a[j // 2, i // 2].copy(), a[j + j // 2, i // 2].copy()]
        )
    return out


def flip(x):
    y = x[:, :, ::-1, :][:, :, :, [0, 5, 4, 3, 2, 1, 6, 7]].copy()
    y[:, :, :, 6] *= -1
    return y


def pair(patches):
    x = np.stack(patches)
    return np.concatenate([x, flip(x)]).reshape(2 * len(x), -1).astype(float)


def fit(pos, neg, initial=None):
    # Equal total mass for each class, with regularization and squared hinge loss.
    X, Y = pair(pos), pair(neg)
    center = Y.mean(0)
    X -= center
    Y -= center
    if initial is not None:
        initial = initial.copy()
        initial[-1] += initial[:-1] @ center
    scale = 0.75 * len(Y) / len(X)

    def loss(z):
        w, b = z[:-1], z[-1]
        u = np.minimum(X @ w + b - 1, 0)
        v = np.maximum(Y @ w + b + 1, 0)
        return (
            0.5 * (6 * (w @ w) + scale * (u @ u) + v @ v),
            np.r_[6 * w + (scale * u) @ X + v @ Y, scale * u.sum() + v.sum()],
        )

    ans = minimize(
        loss,
        np.zeros(X.shape[1] + 1) if initial is None else initial,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-8},
    )
    if not ans.success:
        raise ArithmeticError(ans.message)
    ans.x[-1] -= ans.x[:-1] @ center
    return ans.x


def hard(task):
    g, marks, roles, weights, cut = task
    result = []
    for role, peaks in zip(roles, scan(g, weights, cut, patches=True), strict=True):
        for value, x, y, d, patch in peaks:
            if all(
                name != role or abs(x - u) > 0.38 * r or abs(y - v) > 0.35 * r
                for name, u, v, r, _ in parts(marks)
            ):
                result.append((role, patch))
    return result


def load(uid):
    return cv.cvtColor(image(uid, False), cv.COLOR_RGB2GRAY)


def measure(marks, ids, pool, frames=None):
    rng = np.random.default_rng(5218)
    ids = sorted(ids)
    rng.shuffle(ids)
    if frames is None:
        frames = dict(zip(ids, pool.map(load, ids, chunksize=12), strict=True))
    positives = defaultdict(list)
    aspects = defaultdict(list)
    tasks = [(frames[i], t) for i, t in marks.items()]
    for data in pool.map(positive, tasks, chunksize=5):
        for k, q, r in data:
            positives[k].append(q)
            aspects[k].append(r)
    roles = sorted(k for k, v in positives.items() if len(v) >= 25)
    print(
        "positive",
        [(k, len(positives[k]), round(float(np.median(aspects[k])), 2)) for k in roles],
        flush=True,
    )
    negatives = [
        q
        for batch in pool.map(random_patches, [frames[i] for i in ids[:40]])
        for q in batch
    ]
    neg = {k: list(negatives) for k in roles}
    old = {}
    for end in (340, 940, 0):
        old = dict(
            zip(
                roles,
                pool.starmap(fit, [(positives[k], neg[k], old.get(k)) for k in roles]),
                strict=True,
            )
        )
        w = np.stack(list(old.values()))
        if not end:
            break
        tasks = (
            (
                frames[i],
                marks.get(i, []),
                roles,
                w[:, :-1].astype("f"),
                -w[:, -1] - 0.86,
            )
            for i in ids[:end]
        )
        for data in pool.imap(hard, tasks, chunksize=8):
            for k, q in data:
                neg[k].append(q)
        print("hard", end, [len(neg[k]) for k in roles], flush=True)
    return {
        k: [
            round(float(np.median(aspects[k])), 3),
            np.rint(old[k] * 100000).astype(int).tolist(),
        ]
        for k in roles
    }


def build(workers):
    marks = {
        int(i): r
        for i, r in json.loads((HERE / "anchor_marks.json").read_bytes()).items()
    }
    groups, small = splits()
    allowed = set(groups["development"] + groups["reserved"]) - set(small)
    if not set(marks) <= allowed:
        raise ValueError("mark outside training set")
    with Pool(workers) as pool:
        return measure(marks, allowed, pool)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    cv.setNumThreads(1)
    args.output.write_text(
        json.dumps(build(args.workers), separators=(",", ":")) + "\n"
    )
