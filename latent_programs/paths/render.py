"""Render all 520 trials from both new generators and retain the entire comparison."""

from recurrence.render import run

from .data import CACHE
from .studio import MODELS, programs, write

NAMES = ("previous", "local", "paths")

if __name__ == "__main__":
    run(models=MODELS, planner=programs, writer=write, cache=CACHE, labels=NAMES)
