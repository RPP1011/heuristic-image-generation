"""Control with identical scale factors assigned in the opposite order."""

from quality.generate import main

from .generate import ROOT as BASE
from .generate import plan as transfer

ROOT = BASE / "opposite"


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    return transfer(prompt, seed, lessons, corrected=corrected, sign=-1)


if __name__ == "__main__":
    main(plan)
