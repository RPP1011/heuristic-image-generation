"""Ridge regression on within-gesture contrasts, with diagonal regularization."""

import json
import sys


def fit(data):
    n = len(data["columns"])
    m = [r[:] for r in data["moment"][:n]]
    for i, row in enumerate(m):
        row[i] += 0.21 * row[i] + 1e-5
    for i, row in enumerate(m):
        v = row[i]
        row[:] = [u / v for u in row]
        for j, target in enumerate(m):
            if i != j:
                k = target[i]
                target[:] = [x - k * y for x, y in zip(target, row, strict=True)]
    return {"weights": [round(4096 * r[-1]) for r in m]}


if __name__ == "__main__":
    data = (
        json.loads("".join(sys.argv[1:])) if len(sys.argv) > 1 else json.load(sys.stdin)
    )
    print(json.dumps(fit(data), separators=(",", ":")))
