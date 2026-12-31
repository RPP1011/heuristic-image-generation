"""Match the energy and amount of sharing without color guidance."""

from quality.generate import main

from .data import ROOT as BASE
from .guided import plan as compose

ROOT = BASE / "uniform"


def plan(prompt, seed=23, lessons=True, *, corrected=False, measure=None):
    return compose(
        prompt, seed, lessons, corrected=corrected, guided=False, measure=measure
    )


if __name__ == "__main__":
    main(plan)
