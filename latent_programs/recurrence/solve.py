"""Fit a shared regularized inverse covariance using only aggregate moments."""

import json
import sys

RIDGE = 0.28
SCALE = 65536


def fit(moments):
    n = moments["dim"]
    c = [[0.0] * n for _ in range(n)]
    values = iter(moments["cov"])
    for i in range(n):
        for j in range(i, n):
            c[i][j] = c[j][i] = next(values) / 2**24
    assert next(values, None) is None
    for i in range(n):
        c[i][i] += RIDGE * max(c[i][i], 1e-4)
        c[i] += [float(i == j) for j in range(n)]
    # Gauss-Jordan elimination on a strictly positive definite matrix.
    for i, row in enumerate(c):
        assert row[i] > 0
        row[:] = [x / row[i] for x in row]
        for j, v in enumerate(c):
            if j == i:
                continue
            k = v[i]
            v[:] = [x - k * z for x, z in zip(v, row, strict=True)]
    return {
        "dim": n,
        "scale": SCALE,
        "mean": moments["mean"],
        "precision": [
            round(x * SCALE) for i, row in enumerate(c) for x in row[n + i :]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), separators=(",", ":")))
