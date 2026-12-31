"""Fit the shared occupancy predictor with anonymous, word-balanced moments."""

import json
import sys


def solve(d):
    p = len(d["columns"])
    a = [[0.0] * (p + 1) for _ in range(p + 1)]
    values = iter(d["upper"])
    for i in range(p + 1):
        for j in range(i, p + 1):
            a[i][j] = a[j][i] = next(values) / 1e10
    # Ridge on all features except the intercept. Solve the small SPD system.
    for i in range(1, p):
        a[i][i] += 0.00085
    for i in range(p):
        pivot = a[i][i]
        assert pivot > 0
        a[i] = [x / pivot for x in a[i]]
        for j in range(p):
            if j != i:
                c = a[j][i]
                a[j] = [v - c * u for v, u in zip(a[j], a[i])]
    return {
        "columns": d["columns"],
        "scale": d["scale"],
        "beta": [round(r[-1] * d["scale"]) for r in a[:-1]],
    }


if __name__ == "__main__":
    d = json.loads("".join(sys.argv[1:])) if len(sys.argv) > 1 else json.load(sys.stdin)
    print(json.dumps(solve(d), separators=(",", ":")))
