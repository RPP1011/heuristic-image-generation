"""Exact all-example cosine via class means. No change to generation or test predictions."""

from time import perf_counter

import numpy as np

from claims.data import PANELS

from .data import ROOT
from .features import BASE, SCALE, WORDS
from .vote import BLOCKS, METHODS, design, load, norm


def summarize(bank):
    original = np.isin(bank["words"], WORDS[:BASE])
    data = {}
    for name in BLOCKS:
        x = bank[name].astype("f") / SCALE
        data[name + "_center"] = x[original].mean(0)
        data[name + "_scale"] = np.maximum(0.01, x[original].std(0))
    features = encode(data, bank)
    data["means"] = np.stack([features[bank["words"] == w].mean(0) for w in WORDS])
    data["words"] = np.array(WORDS)
    return data


def encode(data, features):
    return np.column_stack(
        [
            norm(
                np.clip(
                    (features[name].astype("f") / SCALE - data[name + "_center"])
                    / data[name + "_scale"],
                    -5,
                    5,
                )
            )
            for name in BLOCKS
        ]
    )


def score(data, features):
    return encode(data, features) @ data["means"].T / len(BLOCKS)


def timings(x, y, ix, c):
    # Same metric and batch size. The slow kernel reduces the same 3052
    # scores by word rather than sorting any neighbors or computing controls.
    sort = np.argsort(ix, kind="stable")
    ordered = x[sort]
    n = np.bincount(ix)
    first = np.cumsum(n) - n

    def slow():
        return np.add.reduceat(y @ ordered.T, first, axis=1) / (len(BLOCKS) * n)

    def fast():
        return y @ c.T / len(BLOCKS)

    error = float(np.max(np.abs(slow() - fast())))
    assert error < 2e-6
    times = [[], []]
    for j in range(12):
        for i in (j % 2, 1 - j % 2):
            t0 = perf_counter()
            (slow, fast)[i]()
            times[i].append((perf_counter() - t0) * 1000)
    return {
        "original_ms": times[0],
        "means_ms": times[1],
        "median_ms": np.median(times, axis=1).tolist(),
        "max_abs": error,
    }


def main():
    import json
    import os
    import platform

    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    d = load("sources")
    means = summarize(d)
    np.savez_compressed(ROOT / "means.npz", **means)
    ix = np.array([WORDS.index(w) for w in d["words"]])
    x = encode(means, d)
    np.testing.assert_array_equal(
        x, np.column_stack(design(d, d, np.isin(d["words"], WORDS[:BASE]))[:3])
    )
    results = {
        "version": np.__version__,
        "machine": platform.machine(),
        "shape": [list(x.shape), list(means["means"].shape)],
        "bytes": [x.nbytes, means["means"].nbytes],
        "panels": {},
    }
    for split in PANELS:
        query = load(split)
        y = encode(means, query)
        scores = score(means, query)
        with np.load(ROOT / (split + "-votes.npz")) as f:
            for k in ("ids", "positions", "words"):
                np.testing.assert_array_equal(query[k], f[k])
            original = f["votes"][:, METHODS.index("average")]
            error = np.abs(original - scores[f["rows"], f["cols"]])
            assert np.max(error) < 2e-6
        res = timings(x, y, ix, means["means"])
        res.update(queries=len(y), checks=len(error), stored_max_abs=float(error.max()))
        results["panels"][split] = res
        print(
            split,
            len(y),
            len(error),
            error.max(),
            np.round(res["median_ms"], 3),
            flush=True,
        )
    (ROOT / "speed.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
