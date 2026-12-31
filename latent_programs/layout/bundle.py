"""Pack the geometry editors and generator without training or evaluation data."""

import argparse
from pathlib import Path

from backdrops.bundle import FILES, write
from framing.bundle import ADDED

LAYOUT = [
    "layout/contact.py",
    "layout/data.py",
    "layout/generate.py",
    "layout/mean.py",
    "layout/place.py",
    "layout/shuffled.py",
    "layout/studio.py",
    "run/layout/weights.json",
    "run/layout/words.json",
    "framing/STUDIO.md",
]


def pack(path):
    write(path, files=FILES + ADDED + LAYOUT, guide="layout/STUDIO.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    pack(parser.parse_args().out)
