"""Render both interventions, verifying the appearance comparison changes no geometry."""

from recurrence.render import run

from .data import CACHE
from .studio import MODELS, programs, write

LABELS = ("recurrence", "shape", "directional")

if __name__ == "__main__":
    run(models=MODELS, planner=programs, writer=write, cache=CACHE, labels=LABELS)
