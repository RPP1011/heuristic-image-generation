"""Fit shared contour checks to independently inspected photographs."""

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from . import cluster_shape, radial_shape
from .bezel_shape import context as scene_context
from .cluster_shape import border_context, describe, proposed, simplify
from .generalize_study import image, splits
from .measure_outline import train
from .profile_shape import HERE
from .terrain_shape import evaluate, unpack

ANIMALS = ("dog", "cow", "horse", "elephant", "giraffe", "sheep", "zebra")
SPORTS = ("baseball", "snow", "surf", "skate", "tennis", "other")
DISHES = ("pizza", "bowl", "plate")


def iou(q, items, dish):
    if not len(items):
        return "-", 0
    if dish:
        x, y, r, k, t = q
        h = r * np.hypot(k, t)
        l, a, u, b = x - r, y - h, x + r, y + h
    else:
        (l, a), (u, b) = q.min(0), q.max(0)
    result = []
    for name, x, y, z, t in items:
        area = max(0, min(z, u) - max(l, x)) * max(0, min(t, b) - max(y, a))
        overlap = area / max(1.0, (z - x) * (t - y) + (u - l) * (b - a) - area)
        result.append((overlap, name))
    score, k = max(result)
    return k, score


def examples(data, ids, marks, dish):
    categories = DISHES if dish else SPORTS + ANIMALS
    for i in sorted(ids):
        items = [v for v in marks.get(i, []) if v[0] in categories]
        qs, X = data[i]
        for q, x in zip(qs, X, strict=True):
            name, score = iou(q, items, dish)
            if score >= 0.50:
                yield name, i, q, x
            elif score <= 0.24:
                yield "-", i, q, x


def fit(groups, data, ids, marks, dish, context):
    labels, uids, _, samples = zip(*examples(data, ids, marks, dish), strict=True)
    x = np.asarray(samples, float)
    label = np.array(labels)
    print(
        "overlap",
        Counter(label),
        "photos",
        Counter(k for k, i in set(zip(labels, uids))),
        flush=True,
    )
    model = {}
    rng = np.random.default_rng(1921)
    # Limit correlated negatives from busy scenes.
    neg = np.flatnonzero(label == "-")
    take = rng.choice(neg, min(len(neg), 4800), replace=False)
    pos = np.flatnonzero(label != "-")
    example = np.r_[pos, take]
    c = np.stack([context[i] for i in sorted(ids)])
    for group, roles in groups.items():
        role_samples = np.isin(label, roles)
        if role_samples.sum() < 4:
            continue
        y = np.array(
            [
                1 if any(t[0] in roles for t in marks.get(i, [])) else -1
                for i in sorted(ids)
            ]
        )
        model[group] = {
            "context": train(zip(c, y, strict=True)),
            "local": train(
                zip(x[example], np.where(role_samples[example], 1, -1), strict=True)
            ),
        }
        print("fitted", group, flush=True)
    return model


def hard(i, marks, model):
    """Compare complete candidates with the fragments the first check accepts."""
    choices = []
    items = [v for v in marks.get(i, []) if v[0] in SPORTS]
    if not items:
        return []
    g = read(i)
    objs = proposed(g)
    if not objs:
        return []
    qs, xs = describe(g, objs)
    scores = evaluate(xs, model)
    keep = 0
    for j in np.argsort(-scores)[:36]:
        if scores[j] < 0:
            break
        if np.ptp(qs[j][:, 0]) > np.ptp(qs[j][:, 1]) * 1.25:
            continue
        q, f, _ = simplify(objs[j][-1])
        if f < 0.70 or len(q) < 4:
            continue
        _, b = iou(q, items, False)
        if b < 0.30 or b > 0.60:
            choices.append((border_context(g, q), 1 if b > 0.60 else -1))
            keep += 1
            if keep >= 18:
                break
    return choices


def read(i):
    return cv.cvtColor(image(i, False), cv.COLOR_RGB2GRAY)


def collect(i):
    g = read(i)
    qs, x = cluster_shape.samples(g)
    body = ([np.float32(q) for q in qs], np.asarray(x, "f"))
    dish = radial_shape.describe(g, radial_shape.broad(g))
    return i, scene_context(g), body, dish


def texture_checks(meals, rims, ctx, marks):
    examples = []
    models = [{k: unpack(a) for k, a in v.items()} for v in meals.values()]
    for i, (qs, xs) in rims.items():
        if max(float(evaluate(ctx[i], v["context"])) for v in models) <= 0.6:
            continue
        rgb = image(i, False)
        items = marks.get(i, [])
        values = zip(qs, *[evaluate(xs, v["local"]) for v in models], strict=True)
        for q, score, _, _ in sorted(values, key=lambda t: -t[1] - 0.2 * t[3])[:5]:
            role, s = iou(q, items, True)
            if s >= 0.45 or (score > 1 and not any(t[0] == "pizza" for t in items)):
                label = 1 if role == "pizza" and s >= 0.45 else -1
                examples.append((radial_shape.structure(rgb, q), label))
    return train(examples)


def build(workers):
    marks = {
        int(i): v
        for i, v in json.loads((HERE / "cluster_marks.json").read_bytes()).items()
    }
    groups, small = splits()
    allowed = set(groups["development"] + groups["reserved"]) - set(small)
    if not marks.keys() <= allowed:
        raise ValueError("Mark outside the fitting pool")
    with Pool(workers) as pool:
        ctx, paths, rims = {}, {}, {}
        for i, c, body, dish in pool.imap(collect, sorted(allowed), chunksize=8):
            ctx[i], paths[i], rims[i] = c, body, dish
    people = fit({"sports": SPORTS}, paths, allowed, marks, False, ctx)
    meals = fit(
        {"pizza": ["pizza"], "bowl": ["bowl"], "table": DISHES},
        rims,
        allowed,
        marks,
        True,
        ctx,
    )
    local = unpack(people["sports"]["local"])
    verifier = train([v for i in sorted(marks) for v in hard(i, marks, local)])
    texture = texture_checks(meals, rims, ctx, marks)
    return {
        "people": people,
        "rim": meals["pizza"],
        "dish": meals["table"]["local"],
        "check": verifier,
        "texture": texture,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cv.setNumThreads(1)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(build(args.workers), separators=(",", ":")) + "\n"
    )
