"""Compare three fitted outlines and inspect the source gesture for each of them."""

from functools import partial

from contrastive import studio as prior
from recurrence import studio

from .data import CACHE
from .shape import MODELS, controls

TITLES = ("Previous", "Exclusion", "Gesture area")


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


write = partial(
    prior.write, models=MODELS, control=controls, titles=TITLES, gesture=True
)


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


if __name__ == "__main__":
    prior.main(build)
