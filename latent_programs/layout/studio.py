"""Build an offline geometry editor for the four frozen layouts and the visibility edit."""

import argparse
from pathlib import Path

from backdrops import mean
from backdrops.generate import vocabulary
from discovery.generate import parse
from framing.studio import KEYS, export_layouts

from .contact import separate
from .data import CACHE
from .place import MODES, place


def compact(prompt, seed):
    z = mean.plan(prompt, seed)
    words, relation = parse(prompt, vocabulary())
    if len(words) != 2:
        raise ValueError("Supply two known terms joined by a relation")
    settings = {}

    def frame(groups):
        return [{k: g[k] for k in KEYS} for g in groups]

    for name in MODES:
        groups = [g.copy() for g in z["groups"][1:]]
        place(groups, words, relation, seed, name)
        settings[name] = frame(groups)
        if name == "joint":
            z["shift"] = separate(groups, relation)
            settings["contact"] = frame(groups)
    z["frames"] = settings
    return z


def build(folder=CACHE, prompts=(), seed=23):
    return export_layouts(
        folder,
        prompts,
        seed,
        planner=compact,
        title="Compare pair layouts",
        choices={
            "prior": "Gesture",
            "mean": "Mean",
            "shuffled": "Shuffled",
            "joint": "Joint",
            "contact": "Separate",
        },
        default="joint",
        hint="""scene.shift ? 'Separate adds '+scene.shift+' px between centers along the prompt axis.' : 'Separate leaves the joint layout unchanged.'""",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        print(build(args.out, args.prompts, args.seed).resolve())
    except ValueError as e:
        parser.error(str(e))
