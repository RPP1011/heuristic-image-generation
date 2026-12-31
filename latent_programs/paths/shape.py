"""Bend an individual subject with each of the three material and registration settings."""

from functools import partial

from consensus import generate as previous
from contrastive import shape

from . import generate, local

MODELS = (previous, local, generate)
MESHES = (previous.ROOT, previous.ROOT, generate.ROOT)
controls = partial(shape.controls, models=MODELS, meshes=MESHES)
plan = partial(shape.plan, models=MODELS, meshes=MESHES)

if __name__ == "__main__":
    shape.main(plan)
