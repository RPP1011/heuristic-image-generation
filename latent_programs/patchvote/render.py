"""Draw every frozen prompt and keep original and contour controls available."""

from recurrence.render import run

from .data import CACHE
from .studio import MODELS, programs, write

NAMES = ("previous", "aligned", "memory")

if __name__ == "__main__":
    run(
        models=MODELS,
        planner=programs,
        writer=write,
        cache=CACHE,
        labels=NAMES,
        start=2,
    )
