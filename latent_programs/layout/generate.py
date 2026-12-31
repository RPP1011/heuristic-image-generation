"""Generate from words and a seed using one learned arrangement and the shared renderer."""

from backdrops import mean
from backdrops.generate import vocabulary
from discovery.generate import parse
from quality.generate import main

from .data import ROOT
from .place import place

__all__ = ["ROOT", "plan"]


def plan(prompt, seed=23, lessons=True, *, corrected=False, mode="joint"):
    z = mean.plan(prompt, seed, lessons, corrected=corrected)
    if len(z["groups"]) == 3:
        words, relation = parse(prompt, vocabulary(lessons))
        place(z["groups"][1:], words, relation, seed, mode)
    return z


if __name__ == "__main__":
    main(plan)
