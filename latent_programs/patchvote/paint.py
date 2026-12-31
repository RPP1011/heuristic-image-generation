"""Apply colors and optional mesh deformations to the memory comparison."""

from functools import partial

from claims import paint

from .shape import MODELS
from .shape import plan as bend

plan = partial(paint.plan, models=MODELS, warp=bend)

if __name__ == "__main__":
    paint.main(plan)
