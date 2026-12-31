"""New occlusion by a different link on the three held-out camera rays."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tree.evaluate import point_target, project

from .learn import DEV, HELD, ROOT
from .program import METHODS, predict, with_baseline


def pixel(x, cam):
    uv, z = cam.project(x)
    u, v = np.rint(uv).astype(int).T
    inside = (u >= 0) & (u < 128) & (v >= 0) & (v < 128) & (z > 0)
    return u.clip(0, 127), v.clip(0, 127), z, inside


def margin(x, cam):
    u, v, z, ok = pixel(x, cam)
    front = np.full((128, 128), np.inf)
    np.minimum.at(front, (v[ok], u[ok]), z[ok])
    return np.where(ok, z - front[v, u], 0.0)


def truth(x, links, cam, depth, ref):
    u, v, z, ok = pixel(x, cam)
    gap = z - depth[v, u] / 1000
    valid = ok & (depth[v, u] > 0)
    same = links == ref[v, u]
    return valid & same & (np.abs(gap) < 0.015), valid & ~same & (gap > 0.03)


def metrics(y, score):
    n = int(y.sum())
    if n == 0 or n == len(y):
        raise ValueError("Both classes required for rank comparison")
    auc = (rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    hits = score > 0.03
    tp = int((hits & y).sum())
    return {
        "auc": float(auc),
        "f1": float(2 * tp / (n + hits.sum())),
        "recall": tp / n,
        "positives": int(hits.sum()),
        "hits": tp,
    }


def evaluate(name):
    m = with_baseline(name)
    with np.load(ROOT / f"{name}_eval.npz") as ref:
        links = ref["links"][-1][tuple(m["idx"])]
        labels = ref["query"]
        cameras = [project(p, float(ref["focal"])) for p in ref["cameras"]]
        matrices = ref["transforms"]
    with np.load(ROOT / f"{name}_truth_z.npz") as data:
        depth = data["z"]
    test = np.arange(len(links)) >= len(m["mm"])
    rows = []
    for h in (1, 2):
        points = {k: predict(m, h, k) for k in METHODS}
        actual = point_target(m["xyz"], links, matrices[10 + h])
        for i in range(3):
            start, _ = truth(m["xyz"], links, cameras[i], depth[i], labels[i])
            j = 3 * h + i
            visible, hidden = truth(actual, links, cameras[j], depth[j], labels[j])
            keep = start & test & (visible | hidden)
            rows.append(
                (
                    hidden[keep],
                    {k: margin(x, cameras[j])[keep] for k, x in points.items()},
                )
            )
    ys = np.concatenate([y for y, _ in rows])
    return {
        "name": name,
        "n": len(ys),
        "hidden": int(ys.sum()),
        "scores": {
            k: metrics(ys, np.concatenate([s[k] for _, s in rows])) for k in METHODS
        },
    }


if __name__ == "__main__":
    rows = [evaluate(n) for n in DEV + HELD]
    held = rows[len(DEV) :]
    means = {
        k: {
            stat: float(np.mean([r["scores"][k][stat] for r in held]))
            for stat in ("auc", "f1", "recall")
        }
        for k in METHODS
    }
    print([(r["name"], r["hidden"], r["n"]) for r in rows])
    print(means)
    Path("run/passive_visibility.json").write_text(
        json.dumps({"held": means, "robots": rows}, indent=2) + "\n"
    )
