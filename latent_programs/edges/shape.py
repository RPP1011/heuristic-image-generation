"""Bend an individual subject with previous, exclusion or edge-based boundaries."""

from functools import partial

from contrastive import generate as exclusion
from contrastive import shape
from distinctive import generate as previous

from . import generate

MODELS = (previous, exclusion, generate)
MESHES = (shape.BEFORE, exclusion.ROOT, generate.ROOT)
controls = partial(shape.controls, models=MODELS, meshes=MESHES)
plan = partial(shape.plan, models=MODELS, meshes=MESHES)

if __name__ == "__main__":
    shape.main(plan)
