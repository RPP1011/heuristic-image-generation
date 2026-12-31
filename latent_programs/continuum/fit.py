"""Fit a discrete color refinement grammar. No masks, category IDs or region bank."""

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.tree import DecisionTreeClassifier

from codec import heldout
from continuum.grid import features, leaves, reduce


def examples(a, k, rng):
    size = a.shape[1] // 2
    coarse = reduce(a)
    # Up to k randomly chosen parents per image, without replacement within images.
    draws = np.stack([rng.choice(size * size, k, replace=False) for _ in a])
    groups = []
    targets = []
    for i in range(k):
        y, x = divmod(draws[:, i], size)
        groups.append(features(coarse, a, y, x))
        b = np.arange(len(x))
        targets.append(
            np.concatenate(
                [
                    a[b, 2 * y + u // 2, 2 * x + u % 2] - coarse[b, y, x]
                    for u in range(4)
                ],
                axis=1,
            )
        )
    return np.vstack(groups), np.vstack(targets)


def rules(x, idx, nfields):
    tree = DecisionTreeClassifier(
        max_leaf_nodes=384,
        max_depth=16,
        min_samples_leaf=160,
        random_state=47,
        criterion="entropy",
    )
    tree.fit(x[:, :nfields], idx)
    t = tree.tree_
    result = {
        k: getattr(t, attr).astype(dtype)
        for k, attr, dtype in [
            ("left", "children_left", "i2"),
            ("right", "children_right", "i2"),
            ("threshold", "threshold", "f8"),
            ("feature", "feature", "i2"),
        ]
    }
    hist = np.zeros((len(t.feature), 128))
    np.add.at(hist, (leaves(result, x), idx), 1)
    prior = hist.sum(0) + 1
    hist += 12 * prior / prior.sum()
    result["p"] = (hist / hist.sum(1, keepdims=True)).astype("f")
    return result


def main():
    data = np.load("cache/scenery/samples.npz")
    valid = heldout(data["ids"])
    rgb = data["grids"][..., :3].astype("f")
    weights = {}
    audit = {}
    for n in [16, 8]:
        rng = np.random.default_rng(n * 194)
        x, a = examples(rgb[~valid], 16, rng)
        v, b = examples(rgb[valid], 16, rng)
        k = MiniBatchKMeans(n_clusters=128, random_state=n, batch_size=4096, n_init=2)
        train = k.fit_predict(a)
        labels = k.predict(b)
        freq = np.bincount(train, minlength=128) + 1
        report = {
            "prior": float(-np.log2(freq[labels] / freq.sum()).mean()),
            "fit": len(x),
            "heldout": len(v),
        }
        for fields, name in [(10, "parent"), (14, "neighbors")]:
            w = rules(x, train, fields)
            bits = -np.log2(w["p"][leaves(w, v), labels])
            report[name] = float(bits.mean())
        w["centers"] = k.cluster_centers_
        weights.update({str(n) + "_" + key: value for key, value in w.items()})
        audit[n] = report
        print(n, report, flush=True)
        rgb = reduce(rgb)
    np.savez_compressed("run/continuum.npz", **weights)
    Path("run/continuum_fit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
