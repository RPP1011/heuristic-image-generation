"""Render all 520 trials from the real and displaced controls and retain the entire comparison."""

from recurrence.render import run

from .data import CACHE, GROUPS
from .studio import MODELS, programs, write

NAMES = tuple(GROUPS)

if __name__ == "__main__":
    run(models=MODELS, planner=programs, writer=write, cache=CACHE, labels=NAMES)
