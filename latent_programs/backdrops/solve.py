"""Solve from small aggregate moments only. Python standard library."""

import json
import math
import sys


def factor(cov):
    a = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i + 1):
            rest = cov[i][j] - sum(a[i][k] * a[j][k] for k in range(j))
            a[i][j] = math.sqrt(max(0.04, rest)) if i == j else rest / a[j][j]
    return [[round(256 * v) for v in row] for row in a]


def solve(moment):
    n = len(moment) - 3
    mat = [r[:] for r in moment[:n]]
    for i in range(n):
        mat[i][i] += 0.005 * mat[i][i] + 0.0001
    for i, r in enumerate(mat):
        scale = r[i]
        r[:] = [v / scale for v in r]
        for j, s in enumerate(mat):
            if i != j:
                c = s[i]
                s[:] = [a - c * b for a, b in zip(s, r, strict=True)]
    code = [[round(4096 * v) for v in r[-3:]] for r in mat]
    residual = [[-x / 4096 for x in row] for row in code]
    residual.extend([[int(i == j) for j in range(3)] for i in range(3)])
    m = len(moment)
    cov = [
        [
            sum(
                residual[k][a] * moment[k][h] * residual[h][b]
                for k in range(m)
                for h in range(m)
            )
            for b in range(3)
        ]
        for a in range(3)
    ]
    return code, cov


def model(doc):
    output = {}
    for key, obs in doc.items():
        beta, cov = zip(*(solve(m) for m in obs["moments"]), strict=True)
        counts = obs["counts"]
        avg = [
            [
                sum(w * m[i][j] for w, m in zip(counts, cov, strict=True)) / sum(counts)
                for j in range(3)
            ]
            for i in range(3)
        ]
        output[key] = {
            "mean": list(beta),
            "factor": list(map(factor, cov)),
            "shared": factor(avg),
        }
    return output


if __name__ == "__main__":
    source = (
        json.loads("".join(sys.argv[1:])) if len(sys.argv) > 1 else json.load(sys.stdin)
    )
    print(json.dumps(model(source), separators=(",", ":")))
