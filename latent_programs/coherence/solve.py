"""Two nested ridge fits on per-photo ranking differences. No intercept."""

import json
import sys

Q = 65536


def solve(data):
    def fit(n):
        a = [
            row[:n] + [u]
            for row, u in zip(data["second"][:n], data["mean"][:n], strict=True)
        ]
        for i in range(n):
            a[i][i] += 0.12 * a[i][i] + 0.003
        for i in range(n):
            p = a[i][i]
            assert p > 0
            a[i] = [v / p for v in a[i]]
            for j in range(n):
                if i != j:
                    c = a[j][i]
                    a[j] = [v - c * u for v, u in zip(a[j], a[i], strict=True)]
        return [round(row[-1] * Q) for row in a]

    return {
        "scale": Q,
        "columns": data["columns"],
        "alone": fit(data["first"]),
        "full": fit(len(data["columns"])),
    }


if __name__ == "__main__":
    d = json.loads("".join(sys.argv[1:])) if len(sys.argv) > 1 else json.load(sys.stdin)
    print(json.dumps(solve(d), separators=(",", ":")))
