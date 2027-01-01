"""Fit spatial evidence for broad repeated outlines using separate RGB judgments."""

import json
from pathlib import Path

import numpy as np

from . import plane_shape
from .measure_planes import coverage, local_fit, scene_fit
from .profile_shape import HERE


def gather(marks):
    for i, rs in marks.items():
        for role, l, t, r, b in rs:
            if role not in ("u", "b") or not (0 <= l < r <= 10 and 0 <= t < b <= 10):
                raise ValueError((i, role, l, t, r, b))
    return {int(i): v for i, v in marks.items()}


def fit_scene(pool, ctx, marks):
    order = sorted(ctx)
    x = np.stack([ctx[i] for i in order]).astype("f").astype(float)
    jobs = []
    for k in ("b",):
        y = np.array([any(r[0] == k for r in marks.get(i, [])) for i in order])
        jobs.append((k, x, y))
    return dict(pool.map(scene_fit, jobs))


def region(task):
    g, rs = task
    boxes = [["w", *q] for k, *q in rs if k == "b"]
    return plane_shape.features(g), coverage(boxes)[:, 0], bool(boxes)


def fit_bedding(pool, images, marks):
    rows = pool.imap(
        region, ((images[i], marks.get(i, [])) for i in sorted(images)), chunksize=12
    )
    arrays = zip(*rows, strict=True)
    return local_fit(("b", *arrays))[1]


def learn_motifs(images):
    from sklearn.cluster import MiniBatchKMeans

    from .edge_words import blocks

    rng = np.random.default_rng(131)
    pts = []
    for i in rng.choice(sorted(images), 600, replace=False):
        x = np.vstack([a for a, *_ in blocks(images[i])])
        pts.append(x[rng.choice(len(x), 125, replace=False)])
    model = MiniBatchKMeans(n_clusters=48, batch_size=1024, n_init=1, random_state=189)
    return (
        np.round(model.fit(np.vstack(pts)).cluster_centers_ * 10000).astype("f") / 10000
    )


def regress(x, y):
    """Regularized positive/negative contrast in the space of edge arrangements."""
    from scipy.linalg import solve

    z = x.astype("f")
    mean = z.mean(0)
    z -= mean
    gram = z @ z.T
    sub = y == 1
    coef = solve(gram + np.diag(np.where(sub, 0.45, 2)), y - y.mean(), assume_a="pos")
    w = coef @ z
    offset = float(w @ mean)
    scale = (x @ w - offset)[~sub].std()
    return {
        "weights": np.rint(w / scale * 1e5).astype(int).tolist(),
        "bias": round(-offset / scale, 6),
    }


def describe(task):
    from .edge_words import descriptor

    img, centers = task
    return descriptor(img, centers)


def rebuild(pool):
    import cv2 as cv

    from .generalize_study import image
    from .label_targets import inventory

    record = json.loads((HERE / "span_marks.json").read_bytes())
    order = sorted(record["ids"])
    marks = gather(record["boxes"])
    groups, small = inventory()
    if (
        len(set(order)) != 3300
        or len(order) != 3300
        or set(order) & small
        or set(marks) - set(order)
        or set(order) - set().union(*groups.values())
    ):
        raise ValueError("unexpected fitting set")
    native = set().union(
        *(groups[k] for k in ["additional", "extension", "confirmation"])
    )
    images = {i: cv.cvtColor(image(i, i in native), cv.COLOR_RGB2GRAY) for i in order}
    centers = learn_motifs(images)
    ctx = dict(
        zip(
            order,
            pool.imap(plane_shape.room, images.values(), chunksize=12),
            strict=True,
        )
    )
    scene = fit_scene(pool, ctx, marks)["b"]
    print("scene ready", flush=True)
    local = fit_bedding(pool, images, marks)
    print("local ready", flush=True)
    x = np.stack(
        list(pool.imap(describe, ((images[i], centers) for i in order), chunksize=10))
    )
    y = np.array(
        [1 if any(k == "b" for k, *_ in marks.get(i, [])) else -1 for i in order]
    )
    return {
        "room": scene,
        "centers": np.rint(centers * 1e4).astype(int).tolist(),
        "linear": regress(x, y),
        "local": local,
    }


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool

    import cv2 as cv

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    cv.setNumThreads(1)
    with Pool(args.workers) as pool:
        model = rebuild(pool)
    args.output.write_text(json.dumps(model, separators=(",", ":")) + "\n")
