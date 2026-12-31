"""Small constrained timing fit on aggregated training moments. No third party imports."""

import json
import sys


def mv(a, w):
    return [sum(x * y for x, y in zip(row, w, strict=True)) for row in a]


def fit(d):
    # Find a nonnegative time profile with maximum cross-image agreement
    # relative to total variation. Penalize a single-bin solution.
    n = len(d["lags"])
    x = d["cross"]
    y = d["within"]
    ridge = 0.25 * sum(y[i][i] for i in range(n)) / n
    w = [1 / n] * n
    for _ in range(400):
        a = mv(x, w)
        b = [z + ridge * v for z, v in zip(mv(y, w), w, strict=True)]
        ratio = sum(m * v for m, v in zip(a, w, strict=True)) / sum(
            m * v for m, v in zip(b, w, strict=True)
        )
        scale = max(0.000001, max(map(abs, a)))
        trial = [
            max(0, v + 0.015 * (u - ratio * t) / scale)
            for v, u, t in zip(w, a, b, strict=True)
        ]
        w = [z / sum(trial) for z in trial]
    return {"lags": d["lags"], "weights": [round(z * 4096) for z in w]}


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), separators=(",", ":")))
