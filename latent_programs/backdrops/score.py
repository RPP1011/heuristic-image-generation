"""Test conditional detail prediction on all reserved RGB observations."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from discovery.hidden import interval

from .data import CACHE, ROOT
from .haar import LEVELS, orient, prediction, split, weights
from .teach import photo

METHODS = ["constant", "reverse", "bicubic", "pooled_variance", "full"]


def bits(error, factor):
    # Forward triangular substitution for each cell, then mean over coefficients.
    a, b, c = error.transpose(2, 0, 1)
    i, j, k = (factor[..., q, q] for q in range(3))
    x = a / i
    y = (b - factor[..., 1, 0] * x) / j
    z = (c - factor[..., 2, 0] * x - factor[..., 2, 1] * y) / k
    nll = 1.5 * np.log(2 * np.pi) + np.log(i * j * k) + 0.5 * (x * x + y * y + z * z)
    return float(nll.mean(dtype=float) / (3 * np.log(2)))


def assess(coarse, truth):
    n = len(coarse)
    estimate, factor, vertical = prediction(coarse)
    target = orient(truth, vertical)
    interp = cv2.resize(coarse, (2 * n, 2 * n), interpolation=cv2.INTER_CUBIC)
    cubic = orient(split(interp)[1], vertical)
    # Retain the supplied mean exactly in every method. The sum of the
    # three detail MSEs equals luminance MSE over the four child sites.
    mean = [0, -estimate, cubic, estimate, estimate]
    results = []
    for j, d in enumerate(mean):
        error = target - d
        var = weights()[n]["shared"] if j == 3 else factor
        results.append([3 * np.mean(error * error, dtype=float), bits(error, var)])
    return results


def evaluate(uid):
    cv2.setNumThreads(1)
    y = photo(CACHE / (uid + ".jpg"))
    rows = []
    for _ in reversed(LEVELS):
        y, d = split(y)
        rows.append(assess(y, d))
    return rows[::-1]


def main():
    ids = json.loads((ROOT / "split.json").read_text())["test_ids"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = []
        for i, r in enumerate(pool.map(evaluate, ids, chunksize=8)):
            rows.append(r)
            if (i + 1) % 500 == 0:
                print(i + 1, flush=True)
    x = np.array(rows)
    assert x.shape == (len(ids), 3, 5, 2) and np.isfinite(x).all()
    np.savez_compressed(
        ROOT / "errors.npz", ids=ids, levels=LEVELS, methods=METHODS, values=x
    )
    result = {"photos": len(ids), "methods": METHODS, "metrics": ["mse", "bits"]}
    for i, n in enumerate(LEVELS):
        v = x[:, i]
        stats = result[n] = {"means": interval(v), "savings": interval(v - v[:, [-1]])}
        print(
            n,
            np.array(stats["means"])[..., 0].round(4),
            np.array(stats["savings"])[[2, 3]].round(5),
            flush=True,
        )
    (ROOT / "generalization.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
