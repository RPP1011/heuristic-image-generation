"""Bend an individual subject with each of the three material and support settings."""

from functools import partial

from consensus.data import ROOT as PREVIOUS_MESH
from contrastive import shape
from paths import local as previous

from . import fixed, generate

MODELS = (previous, fixed, generate)
MESHES = (PREVIOUS_MESH, fixed.ROOT, generate.ROOT)
controls = partial(shape.controls, models=MODELS, meshes=MESHES)
plan = partial(shape.plan, models=MODELS, meshes=MESHES)

if __name__ == "__main__":
    shape.main(plan)
