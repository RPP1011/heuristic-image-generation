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
        "run/shared_vocab/primitives.png",
        "vocab_evidence/*.py",
        "vocab_evidence/*.md",
        "run/vocab_evidence/*",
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
