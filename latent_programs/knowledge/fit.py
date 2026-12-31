"""Bounded CPU trainer. Input is aggregate sufficient statistics, no raw data."""

import hashlib
import itertools
import json
import sys


def solve(matrix, rhs):
    # Positive definite ridge system, at most eight rows.
    rows = [a[:] + [b] for a, b in zip(matrix, rhs)]
    for i, r in enumerate(rows):
        scale = r[i]
        rows[i] = [v / scale for v in r]
        for j, t in enumerate(rows):
            if i != j:
                rows[j] = [u - t[i] * v for u, v in zip(t, rows[i])]
    return [r[-1] for r in rows]


def fit(stats):
    g, b, n = stats["gram"], stats["rhs"], stats["n"]
    size = len(b)

    def score(weights):
        w = [k / 255 for k in weights]
        brier = n + sum(
            x * (sum(a * y for a, y in zip(row, w)) - 2 * z)
            for x, row, z in zip(w, g, b)
        )
        return brier + sum(x * x for x in w) + 0.125 * sum(x > 0 for x in w)

    candidates = []
    for k in range(1, size + 1):
        for active in itertools.combinations(range(size), k):
            a = [[g[i][j] + int(i == j) for j in active] for i in active]
            # Solve with one equality constraint, sum(w) = 1.
            u = solve(a, [b[i] for i in active])
            v = solve(a, [1] * k)
            alpha = (sum(u) - 1) / sum(v)
            w = [x - alpha * y for x, y in zip(u, v)]
            if min(w) < -1e-10:
                continue
            q = [0] * size
            for i, x in zip(active, w):
                q[i] = int(255 * x)
            for j in sorted(range(k), key=lambda j: q[active[j]] - 255 * w[j])[
                : 255 - sum(q)
            ]:
                q[active[j]] += 1
            candidates.append((score(q), q))
    best, q = min(candidates)
    return {
        "weights": q,
        "objective": round(best, 8),
        "feasible": len(candidates),
        "n": n,
        "single": [
            round(score([255 * int(i == j) for j in range(size)]), 8)
            for i in range(size)
        ],
    }


def train(raw):
    out = {field: fit(data) for field, data in json.loads(raw).items()}
    return {"statistics_sha256": hashlib.sha256(raw).hexdigest(), "rules": out}


if __name__ == "__main__":
    print(json.dumps(train(sys.stdin.buffer.read()), sort_keys=True, indent=2))
