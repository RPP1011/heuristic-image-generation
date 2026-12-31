"""Fit the deformed silhouettes to both orders without editing any local cell."""

import math

import numpy as np

from discovery.generate import parse
from layout.place import axis_sign
from quality.generate import main

from . import fixed, generate
from .frame import adjust, limits


def fits(both, axis):
    # Parent translations are integral. Exercise both directions even when
    # rounding a dimension makes only one of them feasible.
    if any((np.ceil(-a) > np.floor(256 - b)).any() for a, b in both):
        return False
    return all(
        math.ceil(-a[axis]) + math.ceil(b[axis] - c[axis] + 1) + math.ceil(d[axis])
        <= 256
        for (a, b), (c, d) in (both, both[::-1])
    )


def contain(groups, relation):
    axis, _ = axis_sign(relation)
    original = [(g["width"], g["height"]) for g in groups]
    for percent in range(100, 0, -1):
        for g, (w, h) in zip(groups, original, strict=True):
            g.update(
                width=max(1, round(w * percent / 100)),
                height=max(1, round(h * percent / 100)),
            )
        if fits(list(map(limits, groups)), axis):
            _, ok = adjust(groups, relation)
            assert ok
            return percent
    raise ValueError("No common scale fits both directions")


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = generate.plan(prompt, seed, lessons, corrected=corrected)
    if len(z["groups"]) == 3:
        _, rel = parse(prompt, fixed.vocabulary())
        contain(z["groups"][1:], rel)
    return z


if __name__ == "__main__":
    main(plan)
