"""Bundle the text planner, editable scene runtime, decoder and licenses."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .catalog import ROOT


def release(dest):
    # Keep experimental image detectors, fitted banks and saved predictions out.
    files = []
    for path in (
        "shared_vocab/__init__.py",
        "shared_vocab/__main__.py",
        "shared_vocab/cli.py",
        "shared_vocab/catalog.py",
        "shared_vocab/library.py",
        "shared_vocab/bridge.mjs",
        "shared_vocab/images.py",
        "shared_vocab/frames.py",
        "shared_vocab/faces.py",
        "shared_vocab/grounding.py",
        "shared_vocab/residual.py",
        "shared_vocab/pixel.py",
        "shared_vocab/overlay.py",
        "shared_vocab/test_shared.py",
        "vocab_evidence/__init__.py",
        "vocab_evidence/features.py",
        "vocab_photos/SOURCES.md",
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
            """Shared vocabulary for text planning, editing and replay

Change into latent_programs. Use Node 20+ and Python 3.12 with NumPy, SciPy,
Pillow and opencv-python-headless. Use new output folders for each command.

python3 -B -m shared_vocab list
python3 -B -m shared_vocab plan "two red pandas on a tree branch" plan
python3 -B -m shared_vocab names plan/latent.json
python3 -B -m shared_vocab render plan/latent.json replay
python3 -B -m unittest shared_vocab.test_shared

You can also render a saved latent.json with its matching vocabulary.
Photo inspection tools support existing source maps and reviewed outlines.
This release does not include an automatic photo encoder.
See latent_programs/SCENE_FORMAT.md, latent_programs/vocab_photos/SOURCES.md
and docs/CREDITS.txt. Check source rights before redistribution.
""",
        )
        for f in sorted(set(files)):
            if f.is_file():
                z.write(f, f.relative_to(base))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    release(cli.parse_args().destination)
