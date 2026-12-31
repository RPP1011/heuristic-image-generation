"""Ridge on centered moments. The intercept is unpenalized."""

import json
import sys

Q = 65536


def fit(d):
    n = len(d["columns"])
    x = d["mean"]
    a = [row[:] for row in d["centered"][:n]]
    for i, row in enumerate(a):
        row[i] += 0.25 * row[i] + 1e-6
    for i, row in enumerate(a):
        assert row[i] > 0
        row[:] = [v / row[i] for v in row]
        for j, r in enumerate(a):
            if i != j:
                c = r[i]
                r[:] = [v - c * t for v, t in zip(r, row, strict=True)]
    b = [round(Q * row[-1]) for row in a]
    return {
        "weights": b,
        "intercept": round(
            Q * x[-1] - sum(k * v for k, v in zip(b, x[:-1], strict=True))
        ),
        "constant": round(Q * x[-1]),
        "scale": Q,
    }


if __name__ == "__main__":
    data = (
        json.loads("".join(sys.argv[1:])) if len(sys.argv) > 1 else json.load(sys.stdin)
    )
    print(json.dumps(fit(data), separators=(",", ":")))
