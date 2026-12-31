"""Switch among three fitted programs and test hand edits."""

import argparse
from pathlib import Path

from recurrence import generate as prior
from recurrence import studio

from . import fixed, generate
from .data import CACHE

MODELS = (prior, fixed, generate)
TITLES = ("Previous", "Separate objects", "Regroup poses")


def write(rows, folder, custom=False):
    return studio.write(rows, folder, custom, labels=TITLES)


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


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
