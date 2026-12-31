"""Translation only. Enclose the bent subject using all nonzero-opacity corners."""

import math

import numpy as np

from discovery.generate import parse
from discovery.geometry import SQUARE, matrix
from layout.place import axis_sign
from quality.generate import main

from . import fixed, generate


def limits(g):
    xy = np.array([[p["x"], p["y"]] for p in g["parts"]])
    warp = np.array([p["warp"] for p in g["parts"]])
    q = xy[:, None, :] + 4 * SQUARE + 0.04 * warp
    local = q.reshape(-1, 2) @ matrix(g)[:2, :2].T
    return local.min(0), local.max(0)


def positions(a, b, gap):
    # a,b contain preferred, minimum, maximum positions. Project with an
    # integer lower bound on b-a. Resolve ties by the smaller first position.
    p, x, X = a
    q, y, Y = b
    if Y - x < gap:
        return x, Y, False
    _, i, j = min(
        ((i - p) ** 2 + (j - q) ** 2, i, j)
        for i in range(x, min(X, Y - gap) + 1)
        for j in [max(i + gap, y, min(Y, q))]
    )
    return i, j, True


def adjust(groups, relation):
    axis, sign = axis_sign(relation)
    a, b = groups if sign < 0 else groups[::-1]
    left, right = limits(a), limits(b)
    feasible = True
    clipped = 0
    for d, key in enumerate(["x", "y"]):
        terms = []
        for g, (lo, hi) in zip([a, b], [left, right], strict=True):
            lower, r = math.ceil(-lo[d]), math.floor(256 - hi[d])
            clipped += int(g[key] < lower or g[key] > r)
            if lower > r:
                lower = r = round((lower + r) / 2)
                feasible = False
            terms.append((g[key], lower, r))
        if d == axis:
            gap = math.ceil(left[1][d] - right[0][d] + 1)
            a[key], b[key], ok = positions(*terms, gap)
            feasible &= ok
        else:
            for g, (p, x, X) in zip([a, b], terms, strict=True):
                g[key] = max(x, min(X, p))
    return bool(clipped), feasible


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = generate.plan(prompt, seed, lessons, corrected=corrected)
    if len(z["groups"]) == 3:
        _, rel = parse(prompt, fixed.vocabulary())
        adjust(z["groups"][1:], rel)
    return z


if __name__ == "__main__":
    main(plan)
