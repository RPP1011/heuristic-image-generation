"""Compare three estimates in the shared editable geometry decoder."""

import argparse
from functools import partial
from pathlib import Path

from recurrence import generate as previous
from recurrence import studio

from . import generate, shape
from .data import CACHE

MODELS = (previous, shape, generate)
TITLES = ("Previous structure", "Constrain size", "Also integrate edges")
write = partial(studio.write, labels=TITLES)


def geometry(z):
    def group(g):
        return {
            **g,
            "parts": [
                {k: v for k, v in p.items() if k not in {"rgb", "type", "gain"}}
                for p in g["parts"]
            ],
        }

    return {**z, "groups": [group(g) for g in z["groups"]]}


def programs(prompt, seed):
    states = studio.programs(prompt, seed, MODELS)
    assert geometry(states[1]) == geometry(states[2])
    return states


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=Path("studio"))
    args = parser.parse_args()
    try:
        print(build(args.prompts, args.seed, args.out).resolve())
    except ValueError as e:
        parser.error(str(e))
