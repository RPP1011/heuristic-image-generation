"""Regularized shared discriminant from RGB-motion sufficient statistics only."""

import json
import math
import sys


def coefficients(data, n):
    pos, neg = data["means"]
    bias = [(pos[i] + neg[i]) / 2 for i in range(n)]
    cov = [
        [data["moment"][i][j] - bias[i] * bias[j] for j in range(n)] for i in range(n)
    ]
    augmented = [row + [pos[i] - neg[i]] for i, row in enumerate(cov)]
    for i, row in enumerate(augmented):
        row[i] += 0.15 * cov[i][i] + 1e-4
    for i, row in enumerate(augmented):
        scale = row[i]
        row[:] = [x / scale for x in row]
        for j, other in enumerate(augmented):
            if i != j:
                ratio = other[i]
                other[:] = [a - ratio * b for a, b in zip(other, row, strict=True)]
    w = [row[-1] for row in augmented]
    std = math.sqrt(
        sum(x * y * cov[i][j] for i, x in enumerate(w) for j, y in enumerate(w))
    )
    result = [round(4096 * v / std) for v in w]
    return {
        "weights": result,
        "bias": -round(sum(a * b for a, b in zip(result, bias, strict=True))),
    }


def fit(data):
    return {k: coefficients(data, n) for k, n in [("endpoint", 5), ("full", 12)]}


if __name__ == "__main__":
    print(
        json.dumps(
            fit(json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)),
            separators=(",", ":"),
        )
    )
