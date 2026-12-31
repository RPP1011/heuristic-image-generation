"""Bounded standard library trainer for signed, symmetric two-choice trials."""

import hashlib
import json
import sys

RIDGE = 0.025
QUANT = 4096
VARIANTS = ("position", "point", "simple", "pooled", "direct", "full")


def include(variant, column):
    kernel, block = column.split("/")
    if variant == "position":
        return block == "place"
    if variant == "point":
        return block in {"point", "tone", "texture"}
    if variant == "simple":
        return block in {"place", "point", "tone", "texture"}
    if variant == "pooled":
        return block not in {"axis", "extent"}
    if variant == "direct":
        return kernel == "direct"
    if variant != "full":
        raise ValueError(variant)
    return True


def solve(gram, rhs, active):
    # Gauss-Jordan elimination on a positive definite scaled system.
    a = [
        [gram[i][j] + RIDGE * gram[i][i] * (i == j) for j in active] + [rhs[i]]
        for i in active
    ]
    for i, row in enumerate(a):
        pivot = row[i]
        if pivot <= 0:
            raise ValueError("invalid covariance")
        a[i] = [v / pivot for v in row]
        for j, other in enumerate(a):
            if j != i:
                a[j] = [x - other[i] * y for x, y in zip(other, a[i])]
    weights = [0] * len(rhs)
    for i, row in zip(active, a):
        weights[i] = round(row[-1] * QUANT)
    return weights


def train(raw):
    stats = json.loads(raw)
    columns = stats["columns"]
    rules = []
    for data in stats["folds"]:
        rules.append(
            {
                variant: solve(
                    data["gram"],
                    data["rhs"],
                    [j for j, c in enumerate(columns) if include(variant, c)],
                )
                for variant in VARIANTS
            }
        )
    return {
        "statistics_sha256": hashlib.sha256(raw).hexdigest(),
        "columns": columns,
        "folds": rules,
    }


if __name__ == "__main__":
    print(json.dumps(train(sys.stdin.buffer.read()), separators=(",", ":")))
