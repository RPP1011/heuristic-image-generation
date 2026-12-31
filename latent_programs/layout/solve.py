"""Weighted within-photo regression and finite joint distribution. Standard library."""

import json
import math
import sys

Q = 4096
RIDGE = 5.0
# Each split divides a weighted empirical distribution in half. The first
# three create residual octiles. Then carry mutually compatible variables
# into the leaves rather than recombining independent coordinate quantiles.
AXES = (0, 0, 0, 3, 2, 1)


def strength(data):
    prior = [2 * math.log2(r / Q) for r in data["prior"]]
    n = len(prior)
    rows = [
        [RIDGE * int(i == j) for j in range(n)] + [RIDGE * p]
        for i, p in enumerate(prior)
    ]
    for a, b, _, delta, *_, weight in data["pairs"]:
        w = weight / Q
        for i, j, sign in [(a, b, 1), (b, a, -1)]:
            rows[i][i] += w
            rows[i][j] -= w
            rows[i][-1] += sign * w * delta / Q
    for i, row in enumerate(rows):
        assert row[i] > 0
        row[:] = [x / row[i] for x in row]
        for j, target in enumerate(rows):
            if j == i:
                continue
            k = target[i]
            target[:] = [x - k * z for x, z in zip(target, row, strict=True)]
    return [round(row[-1] * Q) for row in rows]


def center(sample):
    total = sum(m for m, _ in sample)
    assert total > 0
    return [round(sum(m * v[j] for m, v in sample) / total) for j in range(6)]


def pool(sample, axes=AXES):
    if not axes:
        assert len(sample) >= 4
        return [center(sample)]
    left, right = [], []
    mid = sum(m for m, _ in sample) * 0.5
    for m, v in sorted(sample, key=lambda z: (z[1][axes[0]], z[1])):
        keep = max(0, min(m, mid))
        if keep > 0:
            left.append((keep, v))
        if keep < m:
            right.append((m - keep, v))
        mid -= keep
    return pool(left, axes[1:]) + pool(right, axes[1:])


def fit(data):
    sizes = strength(data)
    samples = [[], []]
    for a, b, k, d, r, g, t, x, y, w in data["pairs"]:
        # Both word orders, preserving the handedness of transverse offsets.
        error = d - sizes[a] + sizes[b]
        for sign in [1, -1]:
            samples[k].append((w, [sign * error, r, g, sign * t, x, y]))
    return {
        "strength": sizes,
        "means": [center(sample) for sample in samples],
        "layouts": [pool(sample) for sample in samples],
        "observations": [len(sample) // 2 for sample in samples],
    }


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), separators=(",", ":")))
