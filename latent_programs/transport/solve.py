"""Weighted average over clips, nonnegative ridge regression, cyclic coordinate descent."""

import json
import sys


def fit(data):
    mean = data["mean"]
    a = data["second"]
    n = len(mean)
    x = [0.0] * n
    for _ in range(180):
        for i in range(n):
            rest = sum(a[i][j] * x[j] for j in range(n) if j != i)
            x[i] = max(0.0, (mean[i] - rest) / (1.24 * a[i][i] + 0.002))
    assert sum(x) > 0
    return {
        "weights": [round(65536 * (0.84 * u / sum(x) + 0.16 / n)) for u in x],
        "scale": 65536,
    }


if __name__ == "__main__":
    data = (
        json.loads("".join(sys.argv[1:])) if len(sys.argv) > 1 else json.load(sys.stdin)
    )
    print(json.dumps(fit(data), separators=(",", ":")))
