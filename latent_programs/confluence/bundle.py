"""Inference package. No original photos, assessment files or answer keys."""

import argparse
from pathlib import Path

from backdrops.bundle import write

MODULES = {
    "affinity": "generate",
    "assemblies": "relations",
    "backdrops": "data generate haar mean",
    "claims": "data",
    "confluence": "code data field generate joint manual studio",
    "contours": "focus generate",
    "discovery": "corpus generate geometry learn tiles",
    "distinctive": "data generate",
    "framing": "generate scale",
    "layout": "contact data generate place",
    "pigments": "data generate",
    "quality": "generate",
    "recurrence": "data generate",
    "referents": "generate",
    "tableau": "grammar compose",
}
FILES = [
    "codec.py",
    "discovery/requirements.txt",
    "confluence/editor.html",
    "confluence/solver.js",
    "run/book.npy",
    "run/assemblies/trained.json",
    "run/discovery/spatial.json",
    "run/framing/radii.json",
    "run/layout/weights.json",
    "run/layout/words.json",
    "run/pigments/swatches.json",
    *[
        f"run/{folder}/{phase}.npz"
        for folder in ["claims", "confluence"]
        for phase in ["base", "lessons"]
    ],
    *[
        f"{folder}/{module}.py"
        for folder, modules in MODULES.items()
        for module in modules.split()
    ],
]


def pack(path):
    write(path, files=FILES, guide="confluence/STUDIO.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    pack(parser.parse_args().target)
