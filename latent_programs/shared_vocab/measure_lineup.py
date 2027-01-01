"""Fit compact shared edge templates and structural checks from RGB observations."""

import json
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from .lineup_shape import CELLS, SIDE, grids, peaks
from .measure_anchors import fit
from .profile_shape import HERE


def positives(task):
    g, marks = task
    out = []
    for d, q in grids(g):
        for k, l, t, r, b in marks:
            width = r - l
            h = b - t
            if min(h, width) < 2 or abs(np.log(d / max(h, width))) > 0.16:
                continue
            vx = (l + r) * 0.5 * CELLS / d - 2.25
            vy = (t + b) * 0.5 * CELLS / d - 2.25
            for y in range(round(vy) - 1, round(vy) + 2):
                for x in range(round(vx) - 1, round(vx) + 2):
                    if not (
                        0 <= x <= q.shape[1] - SIDE and 0 <= y <= q.shape[0] - SIDE
                    ):
                        continue
                    if (
                        abs(x - vx) > 0.56 + 0.31 * width / d
                        or abs(y - vy) > 0.56 + 0.31 * h / d
                    ):
                        continue
                    out.append((k, q[y : y + SIDE, x : x + SIDE].copy()))
    return out


def background(task):
    g, seed = task
    rng = np.random.default_rng(seed)
    out = []
    for d, q in grids(g):
        if rng.random() < 0.52:
            continue
        for _ in range(2):
            y = rng.integers(0, q.shape[0] - SIDE + 1)
            x = rng.integers(0, q.shape[1] - SIDE + 1)
            out.append(q[y : y + SIDE, x : x + SIDE].copy())
    return out


def mine(task):
    g, weights = task
    return peaks(g, weights, limit=4, patches=True)


def per_class(positive, negative, initial):
    beta = fit(positive, negative, initial)
    return beta


def templates(pool, images, marks, roles):
    order = sorted(images)
    np.random.default_rng(474).shuffle(order)
    positives_for = defaultdict(list)
    for rows in pool.imap(
        positives, [(images[i], marks[i]) for i in order if i in marks], chunksize=4
    ):
        for k, q in rows:
            positives_for[k].append(q)
    bg = [
        q
        for rows in pool.imap(
            background, [(images[i], j) for j, i in enumerate(order[:176])], chunksize=8
        )
        for q in rows
    ]
    negatives = {k: list(bg) for k in roles}
    params = [None] * len(roles)
    for lo, hi in ((0, 384), (384, 1160), (0, 0)):
        print(
            "fit",
            [(k, len(positives_for[k]), len(negatives[k])) for k in roles],
            flush=True,
        )
        params = pool.starmap(
            per_class,
            [
                (positives_for[k], negatives[k], w)
                for k, w in zip(roles, params, strict=True)
            ],
        )
        weights = np.stack(params).astype("f")[:, :-1].copy()
        ids = order[lo:hi]
        for i, groups in zip(
            ids,
            pool.imap(mine, [(images[i], weights) for i in ids], chunksize=6),
            strict=True,
        ):
            for k, rows in zip(roles, groups, strict=True):
                count = 0
                for _, x, y, d, q in rows:
                    if any(
                        n.split("_")[0] == k.split("_")[0]
                        and abs(x - 0.5 * (l + r)) < max((r - l) * 0.65, 0.23 * d)
                        and abs(y - 0.5 * (t + b)) < max((b - t) * 0.65, 0.23 * d)
                        for n, l, t, r, b in marks.get(i, [])
                    ):
                        continue
                    negatives[k].append(q)
                    count += 1
                    if count >= 2:
                        break
    return {
        k: np.rint(1e5 * w[:-1]).astype(int).tolist()
        for k, w in zip(roles, params, strict=True)
    }


def grouped(marks):
    out = defaultdict(list)
    for i, records in marks.items():
        for name, view, l, t, r, b in records:
            if name == "chair" and view == "partial":
                name = "chair_back"
            if name == "car" and (r - l) > 1.54 * (b - t):
                name = "car_side"
            out[int(i)].append((name, l, t, r, b))
    return out


def labeling(i, groups, marks, roles):
    from .lineup_shape import extent, frame
    from .structural_study import box_iou

    labels = []
    for k, rows in zip(roles, groups, strict=True):
        truth = [
            np.array(q)
            for n, *q in marks.get(i, [])
            if n.split("_")[0] == k.split("_")[0]
        ]
        for _, x, y, d in rows:
            q = frame(extent(k, x, y, d))
            labels.append(max((box_iou(q, v) for v in truth), default=0.0))
    return np.asarray(labels)


def jitter(i, marks):
    for k, l, t, r, b in marks.get(i, []):
        w, h = r - l, b - t
        x, y = (r + l) * 0.5, (t + b) * 0.5
        for ax, ay, scale in [
            (0, 0, 1),
            (-0.05, 0, 0.94),
            (0.05, 0, 1.06),
            (0, -0.06, 1.04),
            (0, 0.06, 0.96),
        ]:
            yield k, (x + ax * w, y + ay * h, w * scale, h * scale)


def extract(task):
    from .lineup_shape import describe, extent

    i, g, groups, marks, roles = task
    labels = labeling(i, groups, marks, roles)
    boxes = [
        extent(k, x, y, d)
        for k, rows in zip(roles, groups, strict=True)
        for _, x, y, d in rows
    ]
    extra = list(jitter(i, marks))
    vals = describe(g, boxes + [q for _, q in extra])
    keys = [k for k, rows in zip(roles, groups, strict=True) for _ in rows] + [
        k for k, _ in extra
    ]
    return keys, vals, np.r_[labels, np.ones(len(extra))]


def rules(task):
    from .measure_near import rules as fitted

    k, vals, labels = task
    print("rule", k, flush=True)
    return k, fitted(
        [
            (v, 1 if y >= 0.42 else -1, 6.0 if y >= 0.42 else 1.0)
            for v, y in zip(vals, labels, strict=True)
            if y >= 0.42 or y <= 0.17
        ]
    )


def estimates(pool, images, marks, roles, found):
    rows = defaultdict(list)
    for keys, vals, labels in pool.imap(
        extract,
        (
            (i, images[i], found[i], {i: marks.get(i, [])}, roles)
            for i in sorted(images)
        ),
        chunksize=12,
    ):
        for k, x, y in zip(keys, vals, labels, strict=True):
            rows[k.split("_")[0]].append((x, y))
    tasks = []
    for k, items in rows.items():
        vals, labels = zip(*items, strict=True)
        tasks.append((k, np.asarray(vals), np.asarray(labels)))
    return dict(pool.map(rules, tasks))


def room(task):
    from .measure_outline import train

    k, contexts, ids, marks = task
    labels = np.array(
        [
            1 if any(r[0].split("_")[0] == k for r in marks.get(i, [])) else -1
            for i in ids
        ]
    )
    return k, train(zip(contexts, labels, strict=True))


def circles(task):
    from .setting_shape import arcs, curves

    i, g = task
    rows = curves(g)
    return i, rows, arcs(g, rows)


def tabletop(pool, images, contexts, marks):
    from .measure_outline import train
    from .setting_shape import bands

    labels = {int(i): v for i, v in marks.items()}
    ids = sorted(images)
    if not set(labels) <= set(ids):
        raise ValueError("unexpected surface mark")
    rings = {}
    q = []
    for i, rr, values in pool.imap(circles, [(i, images[i]) for i in ids], chunksize=8):
        rings[i] = rr
        q.append(np.r_[contexts[i], values])
    words = np.array([labels.get(i, [""])[0] for i in ids])
    x = np.stack(q).astype("f").astype(float)
    y = np.where(words == "meal", 1, -1)
    selected = sorted(labels)
    feature = np.concatenate([bands(images[i], rings[i]) for i in selected])
    indicator = np.concatenate(
        [
            np.where((np.arange(10) + 0.5) * len(images[i]) / 10 >= labels[i][1], 1, -1)
            for i in selected
        ]
    )
    return [
        train(zip(u, v, strict=True))
        for u, v in [
            (x, y),
            (x[:, len(contexts[ids[0]]) :], y),
            (feature, indicator),
            (x, np.where(words == "desk", 1, -1)),
        ]
    ]


def scan(task):
    i, g, w = task
    return i, [[v[:4] for v in rows] for rows in peaks(g, w)]


def rebuild(pool):
    from .bezel_shape import context
    from .generalize_study import image, splits

    data = json.loads((HERE / "lineup_marks.json").read_bytes())
    groups, small = splits()
    base = set(groups["development"] + groups["reserved"]) - small
    extra = set(data["extra"])
    if extra & (base | small):
        raise ValueError("fitting sets overlap")
    ids = sorted(base | extra)
    marks = grouped(data["cars"])
    local = set(data["local_fit"])
    if not set(marks) <= local <= set(ids):
        raise ValueError("unexpected car mark")
    images = {i: cv.cvtColor(image(i, i in extra), cv.COLOR_RGB2GRAY) for i in ids}
    contexts = {
        i: x.astype("f")
        for i, x in zip(
            ids, pool.imap(context, images.values(), chunksize=10), strict=True
        )
    }
    x = np.stack(list(contexts.values())).astype(float)
    _, scene = room(("car", x, ids, marks))
    roles = ["car", "car_side"]
    seed = templates(pool, images, marks, roles)
    weights = np.stack(list(seed.values())).astype("f") / 1e5
    scans = dict(
        pool.imap(scan, [(i, images[i], weights) for i in sorted(local)], chunksize=6)
    )
    model = estimates(pool, {i: images[i] for i in local}, marks, roles, scans)
    params = tabletop(pool, {i: images[i] for i in base}, contexts, data["surfaces"])
    return {
        "scene": scene,
        "templates": seed,
        "local": model["car"],
        "settings": params,
    }


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    cv.setNumThreads(1)
    with Pool(args.workers) as pool:
        votes = rebuild(pool)
    args.output.write_text(json.dumps(votes, separators=(",", ":")) + "\n")
