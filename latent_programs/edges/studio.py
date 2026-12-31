"""Compare editable scene boundaries and inspect the number of added and removed cells."""

from functools import partial

from contrastive import studio as prior
from recurrence import studio

from .data import CACHE
from .shape import MODELS, controls

TITLES = ("Previous", "Exclusion", "Edge")


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


write = partial(prior.write, models=MODELS, control=controls, titles=TITLES, edge=True)


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


if __name__ == "__main__":
    prior.main(build)
