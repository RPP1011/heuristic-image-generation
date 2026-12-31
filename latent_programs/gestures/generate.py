"""Use the same planner with only the foreground estimates changed in training."""

from pathlib import Path

from affinity.generate import compose, read_vocabulary
from quality.generate import main

ROOT = Path("run/gestures")


def vocabulary(lessons=True):
    return read_vocabulary(ROOT, lessons)


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    return compose(prompt, seed, vocabulary(lessons), corrected)


if __name__ == "__main__":
    main(plan)
