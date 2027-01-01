"""Predict an erased parent from anonymized direct geometry across subject families.

Supply the set of object groups and each group's own surfaces. Erase identifiers,
hierarchy, pivots, depth, color and all inherited geometry before feature extraction.
Use the manual parent only for training targets and scoring.
"""

import json
from collections import defaultdict

import numpy as np

from .features import predict, train_forest
from .learn import proper_parts
from .sources import ROSTER, RUN


def direct_boxes(scene, items):
    paths = defaultdict(list)
    for o in scene["surfaces"].values():
        if o["parent"] in items:
            paths[o["parent"]].extend(np.array(o["outline"]).reshape(-1, 2))
    return {k: np.array([np.min(p, 0), np.max(p, 0)]) for k, p in paths.items()}


def pair(a, b):
    # No labels, pivots, or parent-derived bounding boxes.
    c1, c2 = a.mean(0), b.mean(0)
    u, v = np.maximum(a[1] - a[0], 0.1), np.maximum(b[1] - b[0], 0.1)
    d = np.abs(c1 - c2)
    shared = np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]))
    gap = np.maximum(0, d - (u + v) / 2)
    return np.r_[
        np.log(v / u),
        np.log(v.prod() / u.prod()),
        u[0] / u[1],
        v[0] / v[1],
        d / (u + v),
        d / v,
        np.linalg.norm(d) / np.linalg.norm(v),
        gap / (u + v),
        np.linalg.norm(gap),
        shared / u,
        shared / v,
        shared.prod() / u.prod(),
        shared.prod() / v.prod(),
    ]


def observations(scene, name, uid):
    parts = proper_parts(scene, name)
    boxes = direct_boxes(scene, parts)
    rows = []
    for child, info in parts.items():
        if child == name:
            continue
        parent = info["parent"]
        if parent not in boxes or child not in boxes or len(boxes) < 3:
            continue
        # Independent order rules out annotation-order tie breaking.
        choices = sorted(
            (k for k in boxes if k != child), key=lambda k: tuple(boxes[k].flatten())
        )
        a = boxes[child]
        x = np.stack([pair(a, boxes[k]) for k in choices])
        center = np.array(
            [np.linalg.norm(boxes[k].mean(0) - a.mean(0)) for k in choices]
        )
        inside = np.array(
            [
                np.all((boxes[k][0] <= a.mean(0)) & (boxes[k][1] >= a.mean(0)))
                for k in choices
            ]
        )
        sizes = np.array([np.prod(boxes[k][1] - boxes[k][0]) for k in choices])
        control = int(
            np.where(inside, sizes, np.inf).argmin()
            if inside.any()
            else center.argmin()
        )
        rows.append(
            {
                "uid": uid,
                "name": name,
                "child": child,
                "target": parent,
                "choices": choices,
                "x": x,
                "nearest": choices[int(center.argmin())],
                "enclosing": choices[control],
                "has_container": bool(inside.any()),
            }
        )
    return rows


def fit(rows):
    xx, yy, weights = [], [], []
    for r in rows:
        truth = np.array([k == r["target"] for k in r["choices"]], int)
        xx.append(r["x"])
        yy.append(truth)
        weights.extend(np.where(truth, 1, 1 / (len(truth) - 1)))
    return train_forest(np.vstack(xx), np.concatenate(yy), np.array(weights), 64, 32)


def evaluate():
    records = []
    for name, keys in ROSTER.items():
        for uid in keys:
            p = json.loads((RUN / f"teachers/{uid}/scene.json").read_text())
            records += observations(p, name, uid)
    saved = []
    for held in ROSTER:
        model = fit([r for r in records if r["name"] != held])
        for r in records:
            if r["name"] != held:
                continue
            probs = predict(model, r["x"])[:, 1]
            entry = {k: v for k, v in r.items() if k != "x"}
            entry["learned"] = r["choices"][int(probs.argmax())]
            # Exploratory follow-up, chosen after comparing the two controls.
            entry["hybrid"] = (
                entry["enclosing"] if entry["has_container"] else entry["learned"]
            )
            saved.append(entry)

    def summarize(items):
        return {
            "n": len(items),
            **{
                m: sum(r[m] == r["target"] for r in items)
                for m in ("nearest", "enclosing", "learned", "hybrid")
            },
        }

    stats = {s: summarize([r for r in saved if r["name"] == s]) for s in ROSTER}
    stats["all"] = summarize(saved)
    stats["equal_family"] = {
        m: float(np.mean([stats[s][m] / stats[s]["n"] for s in ROSTER]))
        for m in ("nearest", "enclosing", "learned", "hybrid")
    }
    print(stats)
    (RUN / "attachment.json").write_text(
        json.dumps({"summary": stats, "queries": saved}, indent=2) + "\n"
    )
    np.savez_compressed(RUN / "model" / "attachment.npz", forest=fit(records))


if __name__ == "__main__":
    evaluate()
