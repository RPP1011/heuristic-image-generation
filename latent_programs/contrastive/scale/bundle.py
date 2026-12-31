"""Offline generator and two three-way editors for all four boundary rules."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from contrastive.bundle import ADDED, EXTRA, LAYOUT, NEW

EXTENSION = [
    "contrastive/scale/" + k + ".py" for k in ("data", "shape", "studio", "generate")
] + [
    "run/contrastive/scale/" + k + ext
    for k in ("base", "lessons")
    for ext in (".npz", "-mesh.npz", "-sources.json")
]


def pack(path):
    write(
        path,
        files=FILES + ADDED + LAYOUT + NEW + EXTRA + EXTENSION,
        guide="contrastive/scale/STUDIO.md",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
