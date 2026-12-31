"""Paired prompt audit independent of the benchmark. Measures invariance, not quality."""

import json

import numpy as np
from generate import SEEDS, Model

PAIRS = [
    (
        "color assignment",
        "a red bus to the left of a yellow car",
        "a yellow bus to the left of a red car",
    ),
    ("spatial order", "a dog above a chair", "a chair above a dog"),
    ("agent and patient", "a cat chasing a dog", "a dog chasing a cat"),
    ("quantity assignment", "one bottle and three cups", "three bottles and one cup"),
    ("color change", "a red car", "a blue car"),
    ("noun change", "a horse in a field", "a bird in a field"),
]


def examine(m, a, b):
    p, x = m.distribution(a)
    q, y = m.distribution(b)
    equal = 0
    for seed in SEEDS:
        first = m.generate(a, seed)[0]
        second = m.generate(b, seed)[0]
        equal += int(np.array_equal(m.decode(first), m.decode(second)))
    return {
        "prompts": [a, b],
        "recognized": [x, y],
        "layout_total_variation": float(abs(p - q).sum() / 2),
        "identical_outputs": equal,
    }


if __name__ == "__main__":
    model = Model()
    print(json.dumps({key: examine(model, a, b) for key, a, b in PAIRS}, indent=2))
