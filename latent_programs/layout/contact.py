"""An optional visibility constraint on the joint program, before decoding."""

import math

import numpy as np

from backdrops.generate import vocabulary
from discovery.generate import parse
from framing.scale import mask, points
from quality.generate import main

from . import generate
from .place import axis_sign

ROOT = generate.ROOT / "contact"


def separate(groups, relation):
    axis, sign = axis_sign(relation)
    lo, hi = groups if sign < 0 else reversed(groups)
    # Orient the two masks so the second axis is the requested one.
    a, b = (mask(g) for g in (lo, hi))
    if axis:
        a, b = a.T, b.T
    limit = 0.04 * min(a.sum(), b.sum())
    count = np.count_nonzero(a & b)
    if count <= limit:
        return 0
    left = max(0, math.floor(points(lo)[:, axis].min() - 2))
    right = max(0, math.floor(253 - points(hi)[:, axis].max()))
    best = 0
    for step in range(1, min(256, left + right) + 1):
        # The intersection depends only on the relative displacement.
        overlap = np.count_nonzero(a[:, step:] & b[:, :-step])
        if overlap < count:
            count, best = overlap, step
        if count <= limit:
            break
    move = max(best - right, min(left, best // 2))
    key = ("x", "y")[axis]
    lo[key] -= move
    hi[key] += best - move
    return best


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = generate.plan(prompt, seed, lessons, corrected=corrected)
    if len(z["groups"]) == 3:
        _, relation = parse(prompt, vocabulary(lessons))
        separate(z["groups"][1:], relation)
    return z


if __name__ == "__main__":
    main(plan)
