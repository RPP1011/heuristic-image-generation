"""Bounded Runpod fit. Python 3.12 standard library only, JSON on stdin."""

import json
import math
import sys


def unit(x):
    scale = 4 / math.sqrt(sum(a * a for a in x))
    return [scale * a for a in x]


def solve(gram):
    a = [r[:] for r in gram[:-1]]
    for i, r in enumerate(a):
        r[i] += 0.001 * gram[0][0]
    for i, r in enumerate(a):
        a[i] = [x / r[i] for x in r]
        for j, s in enumerate(a):
            if i != j:
                a[j] = [x - y * s[i] for x, y in zip(s, a[i])]
    return [round(r[-1], 7) for r in a]


def fit(d, k=64):
    pts = list(map(unit, d["centers"]))
    weights = d["count"]
    centers = sorted(pts, key=lambda p: -weights[pts.index(p)])[:k]
    for _ in range(15):
        pools = [[0.0] * 16 for _ in centers]
        for pt, w in zip(pts, weights):
            scores = [sum(map(float.__mul__, pt, c)) for c in centers]
            i = scores.index(max(scores))
            pools[i] = [x + w * y for x, y in zip(pools[i], pt)]
        centers = [unit(a) if any(a) else c for a, c in zip(pools, centers)]
    return {
        "motion": solve(d["gram"]),
        "patterns": [[round(x * 32) for x in c] for c in centers],
    }


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), separators=(",", ":")))
