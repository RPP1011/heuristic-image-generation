"""Render and compare object support at fixed grouping across all frozen tasks."""

from recurrence.render import run

from .data import CACHE, GROUPS
from .studio import MODELS, programs, write

if __name__ == "__main__":
    run(
        models=MODELS,
        planner=programs,
        writer=write,
        cache=CACHE,
        labels=GROUPS,
        start=2,
    )
