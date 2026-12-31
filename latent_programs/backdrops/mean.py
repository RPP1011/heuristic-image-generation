"""Use mean detail at every level."""

from quality.generate import main

from .generate import ROOT as BASE
from .generate import plan as generate

ROOT = BASE / "mean"


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    return generate(prompt, seed, lessons, corrected=corrected, draw=False)


if __name__ == "__main__":
    main(plan)
