"""Switch between fixed appearance estimates while testing edits."""

import argparse
from pathlib import Path

from distinctive import generate as prior
from extent.studio import add_controls, geometry
from recurrence import studio

from . import fixed, generate
from .data import CACHE

MODELS = (prior, fixed, generate)
TITLES = ("Region mixture", "Foreground", "Local evidence")


def write(rows, folder, custom=False):
    path = add_controls(studio.write(rows, folder, custom, labels=TITLES))
    page = path.read_text()
    for a, b in [
        ("Integrated edges", "Local evidence"),
        ("Original color", "Foreground"),
        ("Edit a shape and compare surfaces", "Move a region and compare materials"),
    ]:
        assert page.count(a) == 1
        page = page.replace(a, b)
    path.write_text(page)
    if custom:
        from .shape import add_mesh

        return add_mesh(path, rows)
    return path


def programs(prompt, seed):
    states = studio.programs(prompt, seed, MODELS)
    assert geometry(states[0]) == geometry(states[1]) == geometry(states[2])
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
