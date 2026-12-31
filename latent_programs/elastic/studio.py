"""Compare the fixed and bent fits, edit a subject's motion and save its actual cells."""

import argparse
import re
from pathlib import Path

from quality.inspect import compact
from recurrence import generate as prior
from recurrence import studio

from . import fixed, generate
from .data import CACHE

MODELS = (prior, fixed, generate)
TITLES = ("Previous", "Fixed mesh", "Bend mesh")


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


def encode(item, states):
    # Pack the fixed program and its fields only once. The editor expands the same
    # mesh arithmetic into explicit corner coordinates before any pixel is drawn.
    _, (_, terms, seed) = item
    a, b, c = states
    groups = [a["groups"][0], *a["groups"][1:], *b["groups"][1:]]
    for (sites, nodes, weights), g, h in zip(
        generate.controls(" ".join(terms), seed),
        b["groups"][1:],
        c["groups"][1:],
        strict=True,
    ):
        y, x = sites[0]
        p = g["parts"][0]
        g["motion"] = [
            int(4 * x + 2 - p["x"]),
            int(4 * y + 2 - p["y"]),
            nodes.tolist(),
            weights.tolist(),
        ]
        assert g["regions"] == h["regions"] and len(h["parts"]) == len(sites)
    return compact(item, lambda *_: {**a, "groups": groups})


def write(rows, folder, custom=False):
    path = studio.write(rows, folder, custom, labels=TITLES)
    from .editor import attach

    return attach(path)


def build(prompts, seed=23, folder=CACHE):
    if not 0 <= seed < 2**32 or not prompts:
        raise ValueError("Provide a prompt and an unsigned 32-bit seed")
    rows = []
    for i, prompt in enumerate(prompts, 1):
        words = re.findall("[a-z]+", prompt.lower())
        rows.append(
            encode(
                (f"scene {i}", ("custom", words, seed)), programs(" ".join(words), seed)
            )
        )
    return write(rows, folder, True)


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
