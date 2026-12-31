"""Aggregate source-separated calibration trials. No test reader is used here."""

import hashlib
import json
from functools import lru_cache

import numpy as np

from knowledge.fetch import digest

from .data import CACHE
from .model import COLUMNS, DIM, Evidence, contrasts, dictionary, keys, role


def load(split):
    with np.load(CACHE / (split + ".npz"), allow_pickle=False) as t:
        return t["source"], t["word"], t["x"]


@lru_cache(maxsize=50000)
def priority(source):
    return int.from_bytes(hashlib.sha256(source.encode()).digest()[:8], "big")


def aggregate(names, triples, limits):
    sources, words, delta = triples
    ids = np.searchsorted(names, words)
    if not np.array_equal(names[ids], words):
        raise ValueError("unknown support terms")
    order = np.lexsort((np.array([priority(s) for s in sources], dtype=np.uint64), ids))
    ids = ids[order]
    counts = np.bincount(ids, minlength=len(names))
    start = counts.cumsum() - counts
    rank = np.arange(len(ids)) - start[ids]
    output = {}
    for limit in limits:
        keep = rank < limit if limit else np.ones(len(ids), bool)
        subset = ids[keep]
        sums = np.zeros((len(names), DIM), np.int32)
        np.add.at(sums, subset, delta[order[keep]])
        output[limit] = Evidence(names, np.bincount(subset, minlength=len(names)), sums)
    return output


def supports():
    fit = load("fit")
    later = load("revision")
    if not set(fit[0]).isdisjoint(later[0]):
        raise ValueError("source reused at revision")
    names = np.union1d(fit[1], later[1])
    return aggregate(names, fit, [1, 4, 8, None]), aggregate(names, later, [None])[None]


def main():
    fit, later = supports()
    first = fit[None]
    names = first.names
    np.savez_compressed(
        CACHE / "memory.npz",
        names=names,
        initial_n=first.n,
        initial_sums=first.sums,
        later_n=later.n,
        later_sums=later.sums,
    )
    sources, words, x = load("calibrate")
    with (
        np.load(CACHE / "fit.npz") as training,
        np.load(CACHE / "revision.npz") as update,
    ):
        if not set(sources).isdisjoint(
            np.union1d(training["source"], update["source"])
        ):
            raise ValueError("overlapping calibration data")
    stats = []
    lookup = {word: i for i, word in enumerate(names)}
    idx = np.array([lookup.get(w, -1) for w in words])
    for r in range(5):
        maps = dictionary(first, r)
        calibration = np.array([role(r, w) == "calibrate" for w in names])
        use = (idx >= 0) & calibration[idx] & (first.n[idx] >= 8)
        dest = idx[use]
        # Equal mass per term, even for the most frequent words.
        mass = 1 / np.bincount(dest)[dest]
        mass = mass / mass.mean()
        gram = np.zeros((len(COLUMNS), len(COLUMNS)))
        rhs = np.zeros(len(COLUMNS))
        for memory in fit.values():
            q = keys(memory.sums, memory.n, maps)
            h = contrasts(x[use], dest, q).astype(np.float64)
            gram += h.T @ (mass[:, None] * h)
            rhs += h.T @ mass
        n = int(use.sum()) * len(fit)
        basis = sum(role(r, w) == "basis" and n >= 24 for w, n in zip(names, first.n))
        stats.append(
            {
                "n": n,
                "terms": len(np.unique(dest)),
                "basis": int(basis),
                "gram": (gram / n).round(10).tolist(),
                "rhs": (rhs / n).round(10).tolist(),
            }
        )
    report = {
        "columns": COLUMNS,
        "training_sha256": digest(CACHE / "train.json"),
        "folds": stats,
    }
    (CACHE / "statistics.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )
    print(len(names), [(s["n"], s["terms"], s["basis"]) for s in stats])


if __name__ == "__main__":
    main()
