"""Transfer the typical span of a naming gesture to a two-subject layout."""

import json
from functools import lru_cache
from pathlib import Path

from backdrops import mean
from backdrops.generate import vocabulary
from discovery.generate import parse
from quality.generate import main

from .scale import reframe

ROOT = Path("run/framing")


@lru_cache(maxsize=1)
def radii():
    return json.loads((ROOT / "radii.json").read_text())


def plan(prompt, seed=23, lessons=True, *, corrected=False, sign=1):
    z = mean.plan(prompt, seed, lessons, corrected=corrected)
    if len(z["groups"]) == 3:
        words, _ = parse(prompt, vocabulary(lessons))
        reframe(z["groups"][1:], [radii()[w] for w in words], sign)
    return z


if __name__ == "__main__":
    main(plan)
