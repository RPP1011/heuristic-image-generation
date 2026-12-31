"""Package editable colored generation and the signed boundary experiment."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from contrastive.bundle import ADDED, EXTRA, LAYOUT, NEW

EXTENSION = ["edges/" + k + ".py" for k in ("data", "shape", "studio", "generate")] + [
    "run/edges/" + k + ext
    for k in ("base", "lessons")
    for ext in (".npz", "-mesh.npz", "-sources.json")
]


EXTENSION += [
    "pigments/" + k + ".py"
    for k in ("data", "generate", "studio", "shape", "serve", "select/generate")
] + [
    "pigments/paint.js",
    "pigments/controls.html",
    "run/pigments/swatches.json",
    "run/pigments/suite.json",
    "run/pigments/select/excluded.npz",
]


def pack(path):
    write(
        path,
        files=FILES + ADDED + LAYOUT + NEW + EXTRA + EXTENSION,
        guide="pigments/STUDIO.md",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
