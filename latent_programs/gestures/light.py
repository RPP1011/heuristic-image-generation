"""The gesture generator with two optional learned coefficients in the shared renderer."""

import json
from functools import lru_cache

from quality.generate import main

from .generate import ROOT as PRIOR
from .generate import plan as unlit

ROOT = PRIOR / "light"


@lru_cache(maxsize=1)
def parameters():
    return tuple(json.loads((ROOT / "weights.json").read_text())["surface"])


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    z = unlit(prompt, seed, lessons, corrected=corrected)
    z["surface"] = list(parameters())
    return z


if __name__ == "__main__":
    main(plan)
