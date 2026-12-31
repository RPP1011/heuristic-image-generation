"""Preserve the projected motif colors at eight bits per channel."""

from quality.generate import main

from .generate import ROOT as BASE
from .generate import plan as regroup

ROOT = BASE / "direct"


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = regroup(prompt, seed, lessons, corrected=corrected)
    if not corrected:
        z["readout"] = "rgb8"
    return z


if __name__ == "__main__":
    main(plan)
