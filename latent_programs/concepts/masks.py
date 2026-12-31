"""No candidate locations. Only the evaluator sees category names or polygons."""

import json
from itertools import combinations, groupby

import cv2
import numpy as np

from knowledge.fetch import digest
from knowledge.grounding import auc, masks
from program import Model, tokens

from .evaluate import intervals, means, predictors, verify
from .features import DIM, describe
from .index import photos
from .model import OUT, Learner


def summarize(names, sources, table):
    types, idx = np.unique(names, return_inverse=True)
    estimates = {k: means(v, idx) for k, v in table.items()}
    return {
        "types": len(types),
        "images": len(set(sources)),
        "pairs": len(sources),
        "auc": {k: float(v.mean()) for k, v in estimates.items()},
        "auc_gain": intervals(
            {k: table["full"] - v for k, v in table.items() if k != "full"},
            sources,
            names,
        ),
        "categories": {
            name: {
                "n": int((idx == j).sum()),
                **{k: round(float(v[j]), 6) for k, v in estimates.items()},
            }
            for j, name in enumerate(types)
        },
    }


def assign(a, b, left, right):
    u = (a & ~b).ravel()
    v = (b & ~a).ravel()
    if min(u.sum(), v.sum()) < 4:
        return None
    d = left - right
    return 0.5 + 0.5 * np.sign(d[u].mean(0) - d[v].mean(0))


def main():
    cv2.setNumThreads(1)
    inputs, training = verify()
    grids = photos(True, {"book": inputs["validation"]["files"]["book"]})
    if not training.isdisjoint(f"coco/{k}" for k in grids):
        raise ValueError("held-out identity seen while learning")
    learner = Learner()
    fields = predictors(learner)
    old = Model()
    targets = list(masks({int(k) for k in grids}, "val"))
    names = sorted({name for _, name, _ in targets})
    matrices = {}
    missing = {}
    for name in names:
        words = tokens(name)
        known = [learner.lookup[w] for w in words if w in learner.lookup]
        if len(known) != len(words):
            missing[name] = [w for w in words if w not in learner.lookup]
        matrices[name] = np.stack([bank[known].sum(0) for bank in fields.values()])
    table = {k: [] for k in [*fields, "existing"]}
    decisions = []
    for image, items in groupby(targets, key=lambda row: row[0]):
        grid = grids[str(image)]
        x = describe(grid).reshape(-1, DIM).astype(np.float32) / 127
        scene = []
        for _, name, mask in items:
            scores = x @ matrices[name].T
            for field, heat in zip(fields, scores.T):
                table[field].append(auc(heat, mask))
            try:
                prior = old.ground(grid, name)
            except ValueError:
                prior = np.zeros(mask.shape)
            table["existing"].append(auc(prior, mask))
            scene.append((name, mask, np.column_stack([scores, prior.ravel()])))
        for (a, u, first), (b, v, second) in combinations(scene, 2):
            result = assign(u, v, first, second)
            if result is not None:
                decisions.append((image, a + " / " + b, result))
    source, pairs, outcomes = map(np.asarray, zip(*decisions))
    stats = summarize(pairs, source, dict(zip(table, outcomes.T)))
    stats["accuracy"] = stats.pop("auc")
    stats["accuracy_gain"] = stats.pop("auc_gain")
    del stats["categories"]
    (OUT / "bindings.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    labels = np.array([k for i, k, m in targets])
    sources = np.array([i for i, k, m in targets])
    simple = np.array([len(tokens(n)) == 1 for n in labels])
    report = {"missing": missing, "existing_weights": digest(old.folder / "ground.npz")}
    for group, take in [
        ("all", np.ones(len(labels), bool)),
        ("single", simple),
        ("compound", ~simple),
    ]:
        report[group] = summarize(
            labels[take],
            sources[take],
            {k: np.array(v)[take] for k, v in table.items()},
        )
        print(
            group,
            report[group]["types"],
            int(take.sum()),
            report[group]["auc"],
            flush=True,
        )
    (OUT / "masks.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
