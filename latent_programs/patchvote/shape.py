"""Bend an individual subject with each of the three material and support settings."""

from functools import partial

from claims import generate as previous
from contrastive import shape
from integrity import generate as aligned

from . import generate

MODELS = (previous, aligned, generate)
MESHES = (previous.ROOT, aligned.ROOT, generate.ROOT)
controls = partial(shape.controls, models=MODELS, meshes=MESHES)
plan = partial(shape.plan, models=MODELS, meshes=MESHES)

if __name__ == "__main__":
    shape.main(plan)
