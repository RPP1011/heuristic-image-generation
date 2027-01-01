"""Bundle source-free inference, replay, licenses and result records for local use."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .catalog import ROOT


def release(dest):
    files = []
    for path in (
        "shared_vocab/*.py",
        "shared_vocab/*.mjs",
        "shared_vocab/README.md",
        "shared_vocab/SCENES.md",
        "shared_vocab/RESIDUALS.md",
        "shared_vocab/SURFACES.md",
        "shared_vocab/SELECTION.md",
        "shared_vocab/GENERALIZATION.md",
        "shared_vocab/COVERAGE.md",
        "shared_vocab/RECURRENCE.md",
        "shared_vocab/MULTIPLE.md",
        "shared_vocab/GROUNDS.md",
        "shared_vocab/ALIGNMENT.md",
        "shared_vocab/CONTEXT.md",
        "shared_vocab/OUTLINES.md",
        "shared_vocab/STANCE.md",
        "shared_vocab/UPRIGHT.md",
        "shared_vocab/GATHER.md",
        "shared_vocab/ROAD.md",
        "shared_vocab/TRANSIT.md",
        "shared_vocab/SILHOUETTES.md",
        "shared_vocab/STRIDE.md",
        "shared_vocab/FLANK.md",
        "shared_vocab/FELLOWS.md",
        "shared_vocab/RELIEF.md",
        "shared_vocab/SWELL.md",
        "shared_vocab/HINGE.md",
        "shared_vocab/MARCH.md",
        "shared_vocab/ROWS.md",
        "shared_vocab/ANCHORS.md",
        "shared_vocab/CLUSTER.md",
        "shared_vocab/NEAR.md",
        "shared_vocab/SPANS.md",
        "shared_vocab/GAIT.md",
        "shared_vocab/MOTORCAR.md",
        "shared_vocab/DOMES.md",
        "shared_vocab/TABLEWARE.md",
        "shared_vocab/FLIGHT.md",
        "shared_vocab/ARCADE.md",
        "shared_vocab/FORUM.md",
        "shared_vocab/MARKET.md",
        "shared_vocab/COMMONS.md",
        "shared_vocab/PLAZA.md",
        "shared_vocab/SQUARE.md",
        "shared_vocab/AVENUE.md",
        "shared_vocab/COURT.md",
        "shared_vocab/CROSSING.md",
        "shared_vocab/ORCHARD.md",
        "shared_vocab/HARBOR.md",
        "shared_vocab/LABEL_RULES.md",
        "shared_vocab/COVE.md",
        "shared_vocab/REEF.md",
        "shared_vocab/LAGOON.md",
        "shared_vocab/SOUNDINGS.md",
        "shared_vocab/CHILD_GRAMMAR.md",
        "shared_vocab/GRAMMAR_SEGMENTS.md",
        "shared_vocab/CENSUS.md",
        "shared_vocab/PLANES.md",
        "shared_vocab/OBJECTS.md",
        "run/shared_vocab/primitives.png",
        "vocab_evidence/__init__.py",
        "vocab_evidence/features.py",
        "vocab_evidence/saliency.py",
        "vocab_evidence/*.md",
        "run/vocab_evidence/evaluation.json",
        "semantic_fit/pool.json",
        "semantic_fit/roster.json",
        "vocab_photos/picks.json",
        "vocab_photos/SOURCES.md",
        "vocab_photos/README.md",
        "run/shared_vocab/*.json",
        "run/vocab_struct/subjects.json",
        "vocab_struct/README.md",
        "vocab_sketch/README.md",
        "vocab_posters/README.md",
        "run/book.npy",
        "codec.py",
        "posebank/install.py",
        "confluence/code.py",
        "sill/program.py",
        "tabby/program.py",
        "tabby/lettering.py",
        "tabby/patterns.py",
        "tabby/fonts/*",
        "SCENE_FORMAT.md",
    ):
        files.extend(ROOT.glob(path))
    base = ROOT.parent
    for name in (
        "generator/*.mjs",
        "generator/worlds/*.mjs",
        "vocabulary.json",
        "renderer.mjs",
        "patterns.mjs",
        "codec.mjs",
        "CREDITS.txt",
        "WORDNET-LICENSE.txt",
    ):
        files.extend((base / "docs").glob(name))
    with ZipFile(dest, "w", ZIP_DEFLATED) as z:
        z.writestr(
            "README.txt",
            """Shared vocabulary inference and replay, local research build

Change into latent_programs. Use Node 20+ and Python 3.12 with numpy, scipy, Pillow
and opencv-python-headless. Example commands use new output folders.

python3 -B -m shared_vocab list
python3 -B -m shared_vocab plan "two red pandas on a tree branch" plan
python3 -B -m shared_vocab encode /path/to/photo.jpg seen --evidence
python3 -B -m shared_vocab names seen/latent.json
python3 -B -m shared_vocab.branch_probe /path/to/photo.jpg trial --balance 0.25 --limit 1
python3 -B -m shared_vocab parts seen/latent.json /path/to/photo.jpg surfaces --budget 128
python3 -B -m shared_vocab locate seen/latent.json --photo /path/to/photo.jpg --overlay evidence.png
python3 -B -m shared_vocab render seen/latent.json replay
python3 -B -m shared_vocab encode /path/to/photo.jpg fitted --detail
python3 -B -m unittest shared_vocab.test_shared shared_vocab.test_environment shared_vocab.test_names

The bundle contains the compiled catalog, runtime, records and study notes.
Catalog rebuilding, training and original photos require the full research checkout
and local training cache. See latent_programs/shared_vocab/README.md,
latent_programs/vocab_photos/SOURCES.md and docs/CREDITS.txt for details and
source restrictions. Check source rights before redistribution.
""",
        )
        for f in sorted(set(files)):
            if f.is_file():
                z.write(f, f.relative_to(base))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    release(cli.parse_args().destination)
