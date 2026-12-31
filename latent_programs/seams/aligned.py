"""Sample one scene from the fixed-source model."""

from affinity.generate import compose, read_vocabulary
from quality.generate import main

from .landmarks import ROOT


def vocabulary(lessons=True):
    return read_vocabulary(ROOT, lessons)


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    return compose(prompt, seed, vocabulary(lessons), corrected)


if __name__ == "__main__":
    main(plan)
