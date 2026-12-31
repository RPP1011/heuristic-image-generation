"""Let a learned word select an address for an explicitly specified color edit."""

import json
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from branches import tree
from knowledge.render import Program, base, groups, replay

from .features import describe
from .model import OUT, Learner


@lru_cache(maxsize=8)
def seed_fields(seed):
    return describe(base(seed)).astype(np.float32) / 127


def write(learner, word, seed=23, delta=(4, -2, 1)):
    if not learner.evidence(word)[0]:
        raise ValueError("teach the word before using it as a selector")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid seed")
    heat = seed_fields(seed) @ learner.compile(word)
    if not np.ptp(heat):
        raise ValueError("no preference among addresses")
    children, parents, area = groups(seed)
    node = tree.at_area(parents, area, int(heat.argmax()), 64)
    cells = tuple(np.flatnonzero(tree.select(children, [node])).tolist())
    return Program(seed, cells, delta, 0)


def main():
    learner = Learner()
    words = sorted(learner.lookup)
    addresses = {}
    effects = []
    examples = []
    for j, name in enumerate(words):
        seed = j % 8
        p = write(learner, name, seed)
        z, im = replay(p)
        mask = np.zeros(1024, bool)
        mask[list(p.cells)] = True
        mask = mask.reshape(32, 32)
        pixels = mask.repeat(4, 0).repeat(4, 1)
        unchanged = Program(seed, p.cells, (0, 0, 0), 0)
        changed = np.any(im != replay(unchanged)[1], 2)
        copy = Program(**json.loads(json.dumps(asdict(p))))
        if (
            changed[~pixels].any()
            or not np.array_equal(z[~mask], base(seed)[~mask])
            or not np.array_equal(im, replay(copy)[1])
        ):
            raise AssertionError("locality or replay failed")
        effects.append(int(changed.sum()))
        addresses.setdefault(seed, []).append(p.cells)
        if j % 500 == 0:
            examples.append(
                {"term": name, "program": asdict(p), "pixels": int(changed.sum())}
            )
    distinct = sum(len(set(items)) for items in addresses.values())
    swaps = sum(
        a != items[(i + len(items) // 2) % len(items)]
        for items in addresses.values()
        for i, a in enumerate(items)
    )
    results = {
        "terms": len(words),
        "distinct_seed_and_address": distinct,
        "substitutions_changing_address": swaps,
        "unchanged": effects.count(0),
        "median_pixels": float(np.median(effects)),
        "replay_or_locality_failures": 0,
        "examples": examples,
    }
    print({k: v for k, v in results.items() if k != "examples"})
    (OUT / "edits.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
