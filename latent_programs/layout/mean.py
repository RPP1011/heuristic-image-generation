"""Control for joint arrangement sampling."""

from functools import partial

from quality.generate import main

from .data import ROOT as BASE
from .generate import plan as generate

ROOT = BASE / "mean"
plan = partial(generate, mode="mean")

if __name__ == "__main__":
    main(plan)
