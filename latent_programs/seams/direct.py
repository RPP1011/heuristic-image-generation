"""Preserve the projected motif colors at eight bits per channel."""

from quality.generate import main

from .aligned import plan as aligned
from .generate import ROOT as BASE

ROOT = BASE / "direct"


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = aligned(prompt, seed, lessons, corrected=corrected)
    if not corrected:
        z["readout"] = "rgb8"
    return z


if __name__ == "__main__":
    main(plan)
