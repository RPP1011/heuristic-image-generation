"""Render and compare object support and grouping across all frozen tasks."""

from recurrence.render import run

from .data import CACHE
from .studio import MODELS, programs, write

LABELS = ("recurrence", "generic", "distinctive")

if __name__ == "__main__":
    run(models=MODELS, planner=programs, writer=write, cache=CACHE, labels=LABELS)
