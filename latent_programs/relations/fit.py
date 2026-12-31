"""Fit image geometry without names, then predict the discrete templates from text."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import softmax

from relations.data import ROOT
from relations.rules import WEIGHTS, terms
from scenery.discover import cluster, nearest


def key(row):
    return row["image"], *sorted((row["a"], row["b"]))


def unique(rows):
    # Pick the first caption ID per photo and unordered noun pair.
    seen = set()
    for r in rows:
        k = key(r)
        if k not in seen:
            yield r
        seen.add(k)


def design(rows, vocab, kind):
    row, col = [], []
    for i, r in enumerate(rows):
        for term in terms(r["a"], r["b"], r["bridge"], kind):
            if term in vocab:
                row.append(i)
                col.append(vocab[term])
    return csr_matrix((np.ones(len(row)), (row, col)), shape=(len(rows), len(vocab)))


def fit(x, labels, k, w):
    rows = np.arange(len(labels))
    penalty = np.full((x.shape[1], 1), 2.0)
    penalty[0] = 0.0

    def loss(u):
        q = u.reshape(-1, k)
        p = softmax(x @ q, axis=1)
        value = (
            -w @ np.log(np.maximum(p[rows, labels], 1e-50))
            + 0.5 * (q * q * penalty).sum()
        )
        p[rows, labels] -= 1
        return value, (x.T @ (p * w[:, None]) + penalty * q).ravel()

    opt = minimize(
        loss,
        np.zeros(k * x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 250, "ftol": 1.0e-10},
    )
    print("solver", opt.nit, opt.message, flush=True)
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(-1, k)


def compute(seed=41021):
    all_rows = json.loads((ROOT / "links.json").read_text())
    train = [r for r in all_rows if r["split"] == "fit"]
    test = list(unique(r for r in all_rows if r["split"] != "fit"))
    assert not {r["image"] for r in train} & {r["image"] for r in test}
    known = {key(r)[1:] for r in train}
    assert all(key(r)[1:] not in known for r in test if r["split"] == "novel")
    counts = Counter(map(key, train))
    weights = np.array([1 / counts[key(r)] for r in train])

    # Absolute horizontal displacement removes the arbitrary reflection.
    # Clip unusually distant pairs before fitting, score all raw targets.
    def bounded(rows):
        return np.clip([r["target"] for r in rows], [0, -2, -2], [2, 2, 2])

    centers = cluster(bounded(list(unique(train))), 24, seed, rounds=50)
    labels = nearest(bounded(train), centers)
    target = nearest(bounded(test), centers)
    actual = np.array([r["target"] for r in test])
    record = {
        "fit_links": len(train),
        "fit_pairs": len(counts),
        "fit_images": len({r["image"] for r in train}),
        "known_pairs": len(known),
    }
    loss = {}
    modes = {}

    def evaluate(kind, p):
        bits = -np.log2(p[np.arange(len(target)), target])
        error = abs(actual - p @ centers)
        loss[kind] = np.column_stack((bits, error.mean(1), error))
        modes[kind] = p.argmax(1)
        print(kind, loss[kind].mean(0), flush=True)

    for kind in ("prior", "nouns", "phrase", "combined", "interactions"):
        freq = Counter(
            t for r in train for t in terms(r["a"], r["b"], r["bridge"], kind)
        )
        vocab = {
            t: i
            for i, t in enumerate(
                ["prior"]
                + sorted(t for t, n in freq.items() if n >= 12 and t != "prior")
            )
        }
        matrix = design(train, vocab, kind)
        print(kind, matrix.shape, flush=True)
        coef = fit(matrix, labels, 24, weights)
        evaluate(kind, softmax(design(test, vocab, kind) @ coef, axis=1))
        if kind == "combined":
            np.savez_compressed(WEIGHTS, centers=centers, keys=list(vocab), values=coef)
            rng = np.random.default_rng(542)
            scrambled = [r.copy() for r in test]
            for split in ("ordinary", "novel"):
                indices = [i for i, r in enumerate(test) if r["split"] == split]
                for i, j in zip(indices, rng.permutation(indices)):
                    scrambled[i]["bridge"] = test[j]["bridge"]
            evaluate("shuffled", softmax(design(scrambled, vocab, kind) @ coef, axis=1))
    for split in ("ordinary", "novel"):
        mask = np.array([r["split"] == split for r in test])
        images, rev = np.unique(
            [r["image"] for r in test if r["split"] == split], return_inverse=True
        )
        current = {
            "links": int(mask.sum()),
            "images": len(images),
            "pairs": len({key(r)[1:] for r in test if r["split"] == split}),
        }
        current["metrics"] = {k: v[mask].mean(0).tolist() for k, v in loss.items()}
        current["gains"] = {}
        draws = np.random.default_rng(8204).integers(
            len(images), size=(2000, len(images))
        )
        sizes = np.bincount(rev)[draws].sum(1)
        for k in loss:
            if k == "combined":
                continue
            diff = (loss[k] - loss["combined"])[mask]
            values = []
            for column in (0, 1):
                delta = np.bincount(rev, weights=diff[:, column])[draws].sum(1) / sizes
                values.append(
                    [
                        float(diff[:, column].mean()),
                        *np.percentile(delta, [2.5, 97.5]).tolist(),
                    ]
                )
            current["gains"][k] = values
        record[split] = current
        print(split, current, flush=True)
    Path("run/relation_fit.json").write_text(json.dumps(record, indent=2) + "\n")
    with Path("run/relation_trials.jsonl").open("w") as f:
        for i, r in enumerate(test):
            row = {
                **r,
                "id": int(target[i]),
                "pred": {k: int(v[i]) for k, v in modes.items()},
                "loss": {k: v[i, :2].tolist() for k, v in loss.items()},
            }
            print(json.dumps(row, separators=(",", ":")), file=f)


if __name__ == "__main__":
    compute()
